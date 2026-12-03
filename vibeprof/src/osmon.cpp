// CPU and memory monitor: see osmon.h. Linux only; no MPI calls, so it can be tested on its own.
#include "osmon.h"

#include <fcntl.h>
#include <linux/perf_event.h>
#include <pthread.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <bitset>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

double now_mono_s() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + ts.tv_nsec * 1e-9;
}

bool env_true(const char * name, bool dflt) {
    const char * e = getenv(name);
    if (!e || !*e) return dflt;
    return !(strcmp(e, "0") == 0 || strcmp(e, "off") == 0 || strcmp(e, "no") == 0 || strcmp(e, "false") == 0);
}

// read a small /proc file from offset 0 into buf (keeps the file open: seq_file regenerates on each read)
ssize_t pread_text(int fd, char * buf, size_t n) {
    if (fd < 0) return -1;
    const ssize_t r = pread(fd, buf, n - 1, 0);
    buf[r > 0 ? r : 0] = 0;
    return r;
}

std::string read_file(const char * path) {
    std::string out;
    if (FILE * f = fopen(path, "r")) {
        char b[4096];
        size_t k;
        while ((k = fread(b, 1, sizeof(b), f)) > 0) out.append(b, k);
        fclose(f);
    }
    return out;
}

long long meminfo_kb(const std::string & mi, const char * key) {
    const size_t p = mi.find(key);
    return p == std::string::npos ? -1 : atoll(mi.c_str() + p + strlen(key));
}

void jstr(FILE * f, const std::string & v) {
    fputc('"', f);
    for (unsigned char c : v) {
        if (c == '"' || c == '\\') { fputc('\\', f); fputc(c, f); }
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

// ---- hardware counters (perf_event_open on the calling thread, user space only) ----
struct HwEvent { const char * name; uint32_t type; uint64_t config; };
constexpr uint64_t cache_cfg(uint64_t id, uint64_t op, uint64_t res) { return id | (op << 8) | (res << 16); }
// two groups, each small enough to be scheduled together on any x86/ARM core PMU; the kernel time-shares
// the groups if needed and the counts are scaled by enabled/running time
const HwEvent k_group_a[] = {
    {"cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
    {"instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS},
    {"llc_refs", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_REFERENCES},
    {"llc_misses", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES},
};
const HwEvent k_group_b[] = {
    {"l1d_misses", PERF_TYPE_HW_CACHE, cache_cfg(PERF_COUNT_HW_CACHE_L1D, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)},
    {"dtlb_misses", PERF_TYPE_HW_CACHE, cache_cfg(PERF_COUNT_HW_CACHE_DTLB, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)},
};
constexpr int k_hw = 6;
const char * const k_hw_names[k_hw] = {"cycles", "instructions", "llc_refs", "llc_misses", "l1d_misses", "dtlb_misses"};

struct HwGroup {
    int leader = -1;
    std::vector<int> slot;   // index into k_hw_names for each opened member, in group order
};

long perf_open(perf_event_attr * a, int group_fd) {
    return syscall(SYS_perf_event_open, a, 0 /* this thread */, -1 /* any CPU */, group_fd, PERF_FLAG_FD_CLOEXEC);
}

// ---- samples and per-phase sums ----
struct Sample {
    double wall = 0, run = 0, wait = 0, utime = 0, stime = 0;
    uint64_t slices = 0, minflt = 0, majflt = 0, nvcsw = 0, nivcsw = 0, inblock = 0, oublock = 0;
    uint64_t rss = 0;
    int cpu = -1;
    double hw[k_hw] = {0, 0, 0, 0, 0, 0};
};

struct Acc {
    double wall = 0, run = 0, wait = 0, utime = 0, stime = 0;
    uint64_t slices = 0, minflt = 0, majflt = 0, nvcsw = 0, nivcsw = 0, inblock = 0, oublock = 0, migr = 0, samples = 0;
    uint64_t rss_max = 0;
    int64_t rss_delta = 0;
    double hw[k_hw] = {0, 0, 0, 0, 0, 0};
};

double tv_s(const timeval & t) { return (double) t.tv_sec + t.tv_usec * 1e-6; }

std::string cpu_list(const cpu_set_t & set, int * count) {
    std::string out;
    int n = 0;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set)) continue;
        int e = c;
        while (e + 1 < CPU_SETSIZE && CPU_ISSET(e + 1, &set)) ++e;
        if (!out.empty()) out += ",";
        out += e > c ? std::to_string(c) + "-" + std::to_string(e) : std::to_string(c);
        n += e - c + 1;
        c = e;
    }
    *count = n;
    return out;
}

struct Monitor final : OsMonitor {
    pthread_t main_thread{};
    clockid_t main_clock = CLOCK_THREAD_CPUTIME_ID;
    int fd_sched = -1, fd_statm = -1;
    long page = 4096;
    bool sched_ok = false;            // the kernel reports run-queue delay for this thread
    std::vector<HwGroup> groups;
    std::string hw_status = "off";
    std::vector<std::string> hw_names;
    Sample last;
    uint32_t cur = 0;
    std::vector<Acc> acc;
    std::bitset<4096> cpus_seen;
    // once per rank
    std::string affinity, omp_threads, load_start, load_end;
    int cpus_allowed = 0, threads_end = 0;
    long long mem_total = -1, avail_start = -1, avail_end = -1, maxrss = 0;

    void open_hw() {
        if (!env_true("VIBEPROF_CPUMEM_HW", true)) { hw_status = "disabled (VIBEPROF_CPUMEM_HW=0)"; return; }
        int first_errno = 0;
        auto open_group = [&](const HwEvent * ev, int n) {
            HwGroup g;
            for (int i = 0; i < n; ++i) {
                perf_event_attr a;
                memset(&a, 0, sizeof(a));
                a.size = sizeof(a);
                a.type = ev[i].type;
                a.config = ev[i].config;
                a.disabled = g.leader < 0 ? 1 : 0;
                a.exclude_kernel = 1;   // allowed at perf_event_paranoid <= 2
                a.exclude_hv = 1;
                a.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
                const long fd = perf_open(&a, g.leader);
                if (fd < 0) {
                    if (!first_errno) first_errno = errno;
                    if (g.leader < 0) return;   // no leader: skip the group
                    continue;                   // this event is not supported here: count the others
                }
                if (g.leader < 0) g.leader = (int) fd;
                for (int k = 0; k < k_hw; ++k) if (strcmp(k_hw_names[k], ev[i].name) == 0) g.slot.push_back(k);
                hw_names.push_back(ev[i].name);
            }
            if (g.leader >= 0) groups.push_back(g);
        };
        open_group(k_group_a, (int) (sizeof(k_group_a) / sizeof(k_group_a[0])));
        open_group(k_group_b, (int) (sizeof(k_group_b) / sizeof(k_group_b[0])));
        for (auto & g : groups) {
            ioctl(g.leader, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
            ioctl(g.leader, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
        }
        if (!groups.empty()) { hw_status = "ok"; return; }
        const std::string par = read_file("/proc/sys/kernel/perf_event_paranoid");
        if (first_errno == EACCES || first_errno == EPERM)
            hw_status = "not permitted (kernel.perf_event_paranoid=" + std::to_string(atoi(par.c_str())) + "; needs 2 or lower)";
        else if (first_errno == ENOENT || first_errno == EOPNOTSUPP || first_errno == ENODEV)
            hw_status = "not available on this CPU or virtual machine";
        else
            hw_status = std::string("could not open: ") + strerror(first_errno);
    }

    void read_hw(double * out) {
        for (auto & g : groups) {
            uint64_t buf[3 + 8] = {0};
            const ssize_t r = read(g.leader, buf, sizeof(buf));
            if (r < (ssize_t) (3 * sizeof(uint64_t))) continue;
            const uint64_t nr = buf[0], enabled = buf[1], running = buf[2];
            const double scale = running ? (double) enabled / (double) running : 0.0;   // multiplexed groups
            for (uint64_t i = 0; i < nr && i < g.slot.size(); ++i) out[g.slot[i]] = (double) buf[3 + i] * scale;
        }
    }

    void sample(Sample & x) {
        x.wall = now_mono_s();
        timespec ts;
        if (clock_gettime(main_clock, &ts) == 0) x.run = (double) ts.tv_sec + ts.tv_nsec * 1e-9;
        char b[256];
        if (pread_text(fd_sched, b, sizeof(b)) > 0) {
            unsigned long long run_ns = 0, wait_ns = 0, slices = 0;
            if (sscanf(b, "%llu %llu %llu", &run_ns, &wait_ns, &slices) == 3) {
                x.wait = wait_ns * 1e-9;
                x.slices = slices;
                if (run_ns || wait_ns) sched_ok = true;
            }
        }
        rusage ru;
        if (getrusage(RUSAGE_SELF, &ru) == 0) {
            x.utime = tv_s(ru.ru_utime); x.stime = tv_s(ru.ru_stime);
            x.minflt = ru.ru_minflt; x.majflt = ru.ru_majflt; x.nvcsw = ru.ru_nvcsw; x.nivcsw = ru.ru_nivcsw;
            x.inblock = ru.ru_inblock; x.oublock = ru.ru_oublock;
            if (ru.ru_maxrss > maxrss) maxrss = ru.ru_maxrss;
        }
        if (pread_text(fd_statm, b, sizeof(b)) > 0) {
            unsigned long long size = 0, res = 0;
            if (sscanf(b, "%llu %llu", &size, &res) == 2) x.rss = res * (uint64_t) page;
        }
        x.cpu = pthread_equal(pthread_self(), main_thread) ? sched_getcpu() : -1;
        if (x.cpu >= 0 && x.cpu < (int) cpus_seen.size()) cpus_seen.set(x.cpu);
        read_hw(x.hw);
    }

    void account() {
        Sample x;
        sample(x);
        if (acc.size() <= cur) acc.resize(cur + 1);
        Acc & a = acc[cur];
        a.wall += x.wall - last.wall; a.run += x.run - last.run; a.wait += x.wait - last.wait;
        a.utime += x.utime - last.utime; a.stime += x.stime - last.stime;
        a.slices += x.slices - last.slices; a.minflt += x.minflt - last.minflt; a.majflt += x.majflt - last.majflt;
        a.nvcsw += x.nvcsw - last.nvcsw; a.nivcsw += x.nivcsw - last.nivcsw;
        a.inblock += x.inblock - last.inblock; a.oublock += x.oublock - last.oublock;
        if (x.cpu >= 0 && last.cpu >= 0 && x.cpu != last.cpu) a.migr++;
        if (x.rss > a.rss_max) a.rss_max = x.rss;
        a.rss_delta += (int64_t) x.rss - (int64_t) last.rss;
        for (int k = 0; k < k_hw; ++k) a.hw[k] += x.hw[k] - last.hw[k];
        a.samples++;
        if (x.cpu < 0) x.cpu = last.cpu;
        last = x;
    }

    void on_init() override {
        main_thread = pthread_self();
        if (pthread_getcpuclockid(main_thread, &main_clock) != 0) main_clock = CLOCK_THREAD_CPUTIME_ID;
        fd_sched = open("/proc/thread-self/schedstat", O_RDONLY | O_CLOEXEC);
        if (fd_sched < 0) {
            char p[64];
            snprintf(p, sizeof(p), "/proc/self/task/%ld/schedstat", (long) syscall(SYS_gettid));
            fd_sched = open(p, O_RDONLY | O_CLOEXEC);
        }
        fd_statm = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
        page = sysconf(_SC_PAGESIZE);
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) == 0) affinity = cpu_list(set, &cpus_allowed);
        if (const char * o = getenv("OMP_NUM_THREADS")) omp_threads = o;
        const std::string mi = read_file("/proc/meminfo");
        mem_total = meminfo_kb(mi, "MemTotal:");
        avail_start = meminfo_kb(mi, "MemAvailable:");
        load_start = read_file("/proc/loadavg");
        while (!load_start.empty() && load_start.back() == '\n') load_start.pop_back();
        open_hw();
        sample(last);
        cur = 0;
    }

    void on_phase_change(uint32_t new_phase) override {
        account();
        cur = new_phase;
    }

    void on_finalize() override {
        account();
        for (auto & g : groups) ioctl(g.leader, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
        const std::string st = read_file("/proc/self/status");
        const size_t p = st.find("Threads:");
        if (p != std::string::npos) threads_end = atoi(st.c_str() + p + 8);
        const std::string mi = read_file("/proc/meminfo");
        avail_end = meminfo_kb(mi, "MemAvailable:");
        load_end = read_file("/proc/loadavg");
        while (!load_end.empty() && load_end.back() == '\n') load_end.pop_back();
        if (fd_sched >= 0) close(fd_sched);
        if (fd_statm >= 0) close(fd_statm);
        fd_sched = fd_statm = -1;
    }

    void write_json(FILE * f) override {
        fprintf(f, "\"version\": 1, \"thread\": \"main\", \"cpus_allowed\": %d, \"affinity\": ", cpus_allowed); jstr(f, affinity);
        fprintf(f, ", \"omp_num_threads\": "); jstr(f, omp_threads);
        fprintf(f, ", \"threads_end\": %d, \"cpus_seen\": %zu, \"runqueue\": %s,\n", threads_end, cpus_seen.count(), sched_ok ? "true" : "false");
        fprintf(f, " \"mem_total\": %lld, \"mem_avail_start\": %lld, \"mem_avail_end\": %lld, \"maxrss\": %lld, \"load_start\": ",
                mem_total * 1024, avail_start * 1024, avail_end * 1024, maxrss * 1024);
        jstr(f, load_start);
        fprintf(f, ", \"load_end\": "); jstr(f, load_end);
        fprintf(f, ", \"hw\": "); jstr(f, hw_status);
        fprintf(f, ", \"hw_events\": [");
        for (size_t i = 0; i < hw_names.size(); ++i) { if (i) fputc(',', f); jstr(f, hw_names[i]); }
        fprintf(f, "],\n \"phases\": [");
        bool first = true;
        for (size_t i = 0; i < acc.size(); ++i) {
            const Acc & a = acc[i];
            if (!a.samples) continue;
            fprintf(f, "%s\n  {\"id\": %zu, \"wall\": %.9f, \"run\": %.9f, \"wait\": %.9f, \"slices\": %llu, \"utime\": %.6f, \"stime\": %.6f, "
                    "\"minflt\": %llu, \"majflt\": %llu, \"nvcsw\": %llu, \"nivcsw\": %llu, \"inblock\": %llu, \"oublock\": %llu, "
                    "\"migr\": %llu, \"samples\": %llu, \"rss_max\": %llu, \"rss_delta\": %lld",
                    first ? "" : ",", i, a.wall, a.run, a.wait, (unsigned long long) a.slices, a.utime, a.stime,
                    (unsigned long long) a.minflt, (unsigned long long) a.majflt, (unsigned long long) a.nvcsw, (unsigned long long) a.nivcsw,
                    (unsigned long long) a.inblock, (unsigned long long) a.oublock, (unsigned long long) a.migr,
                    (unsigned long long) a.samples, (unsigned long long) a.rss_max, (long long) a.rss_delta);
            if (!groups.empty()) {
                fprintf(f, ", \"hw\": {");
                bool fh = true;
                for (const auto & n : hw_names)
                    for (int k = 0; k < k_hw; ++k)
                        if (n == k_hw_names[k]) { fprintf(f, "%s\"%s\": %.0f", fh ? "" : ", ", k_hw_names[k], a.hw[k]); fh = false; }
                fprintf(f, "}");
            }
            fprintf(f, "}");
            first = false;
        }
        fprintf(f, "\n ]");
    }
};

}  // namespace

OsMonitor * vibeprof_make_os_monitor(std::string * why) {
    if (!env_true("VIBEPROF_CPUMEM", false)) return nullptr;
    (void) why;
    return new Monitor();
}
