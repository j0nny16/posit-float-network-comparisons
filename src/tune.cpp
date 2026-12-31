// tune.cpp: posit-tune, which finds the fastest settings for this computer by trying them, in about a minute
//
//   posit-tune                 writes posit-tune.txt next to itself, which the programs read when they start
//   posit-tune --card          takes the fastest graphics card even if the processor alone is faster
//   posit-tune --list          only shows the graphics cards that OpenCL finds; fails if there are none
//
// What counts is the time for training steps of the classifier in posit<8,2> and posit<16,2>. First the number of
// threads, then every graphics card: how to multiply bytes on it, how to cut the kernels, and whether the steps are
// faster with it. All results of a card are compared with those of the processor, bit by bit.
//
// A graphics driver may crash or hang. So every card is tried in a process of its own ("--try"), with a limit for its time
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <condition_variable>
#include "probe.hpp"
#include "device/start.hpp"
#include "posit_trainer.hpp"
#include "../nets/classify.hpp"

namespace {
using sw::universal::posit;
using posit_cl::Shape;
using posit_cl::format_text;

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ----- training steps
struct Steps {
	Steps() {
		Options o;
		// Something to learn, much like MNIST: black images with strokes, which depend on the label, and some wrong labels
		Random r(1);
		std::vector<bool> stroke(10 * 100);
		for (std::size_t i = 0; i < stroke.size(); ++i) stroke[i] = r.uniform() < 0.35;
		for (Batch& b : batches) {
			for (std::size_t i = 0; i < o.batch; ++i) {
				const std::size_t label = r.below(10);
				b.label.push_back(static_cast<unsigned short>(r.uniform() < 0.05 ? r.below(10) : label));
				for (std::size_t y = 0; y < 28; ++y) for (std::size_t x = 0; x < 28; ++x) {
					const bool inside = y >= 4 && y < 24 && x >= 4 && x < 24;
					const bool white = inside && stroke[label * 100 + (y - 4) / 2 * 10 + (x - 4) / 2] && r.uniform() < 0.85;
					b.input.push_back(white ? float(r.uniform() * 3.2 - 0.4) : -0.4242f);
				}
			}
		}
		nets.push_back(std::make_unique<PositTrainer<Classify, Types<8, 2>, true>>(o));
		nets.push_back(std::make_unique<PositTrainer<Classify, Types<16, 2>, true>>(o));
	}
	static constexpr const char* names[2] = { "posit<8,2>", "posit<16,2>" };
	// the mean, not the fastest one: with too many threads some steps wait for the slowest thread, and these count
	double seconds(std::size_t net, int steps) {
		const double start = now();
		for (int i = 0; i < steps; ++i) nets[net]->train(batches[done++ % 16]);
		return (now() - start) / steps;
	}
	Batch batches[16];                                        // several, so that the networks do not learn them by heart
	std::size_t done = 0;
	std::vector<std::unique_ptr<Trainer>> nets;
};

unsigned best_threads(Steps& steps) {
	const unsigned most = std::min<unsigned>(device::processors(), LL_THREADS);
	std::vector<unsigned> counts;
	for (unsigned n = most; n >= 1; n = n > 8 ? n - std::max(n / 8, 1u) : n / 2) counts.push_back(n);
	// The clock changes while this runs, above all in a laptop. So only times of the same round are compared, every other
	// round goes the other way, and after the first one only those leave that are far behind
	std::map<unsigned, double> time[2], score;
	set_parallel_threads(most);
	for (const double start = now(); now() - start < 1;) for (std::size_t i = 0; i < 2; ++i) steps.seconds(i, 4);
	for (int round = 0; round < 6; ++round) {
		std::map<unsigned, double> t[2];
		double least[2] = { std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity() };
		for (const unsigned n : counts) {
			set_parallel_threads(n);
			for (std::size_t i = 0; i < 2; ++i) {
				steps.seconds(i, 1);                          // the threads have to start first
				t[i][n] = steps.seconds(i, round == 0 ? 4 : 8);
				least[i] = std::min(least[i], t[i][n]);
				time[i][n] = round == 0 ? t[i][n] : std::min(time[i][n], t[i][n]);
			}
		}
		for (const unsigned n : counts) score[n] += t[0][n] / least[0] + t[1][n] / least[1];
		double best = std::numeric_limits<double>::infinity();
		for (const unsigned n : counts) best = std::min(best, score[n]);
		std::vector<unsigned> left;
		for (const unsigned n : counts) if (score[n] < (round == 0 ? 1.6 : round == 1 ? 1.25 : 1.1) * best) left.push_back(n);
		counts.assign(left.rbegin(), left.rend());
	}
	unsigned best = counts.front();
	for (const unsigned n : counts) if (score[n] < score[best]) best = n;
	std::printf("Threads    %u of %u: %.1f ms per step with posit<8,2>, %.1f ms with posit<16,2>\n", best, most, time[0][best] * 1e3, time[1][best] * 1e3);
	return best;
}

// ----- the shapes of the kernels, for a product as large as those of a network
class Shapes {
public:
	using P = posit<16, 2>;
	Shapes(const cl::Device& device, posit_cl::Settings& settings) : d(device), set(settings), a(d, rows * K), b(d, columns * K), out(d, rows * columns), expected(rows * columns) {
		Random r(2);
		std::vector<P> x(rows * K), y(columns * K);
		for (P& v : x) v = P(0.1 * r.normal());
		for (P& v : y) v = r.uniform() < 0.5 ? P(0) : P(r.normal());
		vectorized::processor::matmul<16, 2>(rows, columns, K, x.data(), K, 1, y.data(), K, 1, nullptr, expected.data());
		std::copy(x.begin(), x.end(), a.fill()); a.give();
		std::copy(y.begin(), y.end(), b.fill()); b.give();
	}
	double seconds() {
		posit_cl::Matmul<16, 2> product(d, set);
		posit_cl::Outlook outlook;
		double best = std::numeric_limits<double>::infinity(), spent = 0;
		for (int i = 0; i < 4 || (i < 20 && spent < 0.03); ++i) {
			const double start = now();
			product(rows, columns, K, posit_cl::View(a, K, 1), posit_cl::View(b, K, 1), out.get(), nullptr, false, &outlook);
			d.finish();
			const double t = now() - start;
			spent += t;
			if (i > 0) best = std::min(best, t);
			if (i == 0) {
				const bool right = std::memcmp(static_cast<const void*>(out.take()), static_cast<const void*>(expected.data()), rows * columns * sizeof(P)) == 0;
				out.done();
				if (!right) { std::printf("           wrong results with the shape %s, not used\n", set.planes.text().c_str()); return std::numeric_limits<double>::infinity(); }
			}
		}
		++trials;
		return best;
	}
	// one property after the other by a factor of two, as long as that helps
	void search(double limit) {
		const double end = now() + limit;
		const std::size_t most = d.info<std::size_t>(CL_DEVICE_MAX_WORK_GROUP_SIZE);
		Shape best = set.planes;
		double fastest = seconds();
		const auto better = [&](const Shape& s) {
			if (now() > end || std::size_t(s.lanes) > most || s.lanes < 8 || s.lanes > 256 || s.rows < 4 || s.rows > 64 || s.width < 1 || s.width > 8 || s.quads < 1 || s.quads > 4 || s.rows * s.width > 128) return false;
			if (s.blocks && (s.lanes != 16 || s.rows != 16)) return false;
			set.planes = s;
			double t = std::numeric_limits<double>::infinity();
			try { t = seconds(); }
			catch (const cl::Error&) {}                   // a shape that this device cannot do
			set.planes = best;
			if (!(t < 0.98 * fastest)) return false;
			fastest = t;
			set.planes = best = s;
			return true;
		};
		for (bool again = true; again && now() < end;) {
			again = false;
			for (int Shape::* p : { &Shape::lanes, &Shape::rows, &Shape::width, &Shape::quads }) for (const bool up : { true, false }) for (;;) {
				Shape s = best;
				s.*p = up ? s.*p * 2 : s.*p / 2;
				if (!better(s)) break;
				again = true;
			}
			Shape s = best;
			s.ahead = !s.ahead;
			again = better(s) || again;
			if (set.subgroups_of_16) { s = best; s.blocks = !s.blocks; again = better(s) || again; }
		}
		set.one_plane = set.planes;
		double settle = fastest;
		const int before = set.settle_lanes;
		int chosen = before;
		for (const int lanes : { 8, 16, 64, 128 }) {
			if (std::size_t(lanes) > most || now() > end + 5) continue;
			set.settle_lanes = lanes;
			try { const double t = seconds(); if (t < 0.98 * settle) { settle = t; chosen = lanes; } }
			catch (const cl::Error&) {}
		}
		set.settle_lanes = chosen;
		std::printf("Kernels    %s, %d items for the exact sums: %.2f ms for a product of %zu x %zu x %zu, after %d trials\n", best.text().c_str(), chosen, settle * 1e3, rows, columns, K, trials);
	}
private:
	static constexpr std::size_t rows = 64, columns = 128 * 196, K = 289;             // the second convolution of the classifier
	const cl::Device& d;
	posit_cl::Settings& set;
	cl::Shared<P> a, b, out;
	std::vector<P> expected;
	int trials = 0;
};

// ends the process if it takes too long
class Watchdog {
public:
	explicit Watchdog(int seconds) : thread([this, seconds] {
		std::unique_lock<std::mutex> l(m);
		if (!c.wait_for(l, std::chrono::seconds(seconds), [&] { return over; })) { std::printf("Card       no answer for %d s, not used\n", seconds); std::fflush(stdout); std::_Exit(4); }
	}) {}
	~Watchdog() { { const std::lock_guard<std::mutex> l(m); over = true; } c.notify_one(); thread.join(); }
private:
	std::mutex m;
	std::condition_variable c;
	bool over = false;
	std::thread thread;
};

constexpr int no_such_card = 10, other_kind = 11;

// the settings for card number "index", and the time of the steps with it, in the file "to". Cards of their own and
// integrated ones have their turns one after the other
int try_card(std::size_t index, unsigned threads, const std::string& to, bool integrated) {
	const Watchdog dog(150);
	set_parallel_threads(threads);
	std::vector<cl::Candidate> all;
	try { all = device::cards(); }
	catch (const cl::Error&) {}                           // no OpenCL
	if (index >= all.size()) return no_such_card;
	const cl::Candidate& c = all[index];
	if ((cl::value_of<cl_bool>(c.id, CL_DEVICE_HOST_UNIFIED_MEMORY) != 0) != integrated) return other_kind;
	device::Tuning t;
	t.processor = device::processor_name();
	t.processors = device::processors();
	t.threads = threads;
	t.card = c.name;
	t.platform = c.platform_name;
	t.driver = cl::text_of(c.id, CL_DRIVER_VERSION);
	std::printf("Card       %s, %s, driver %s\n", t.card.c_str(), t.platform.c_str(), t.driver.c_str());
	std::fflush(stdout);
	try {
		cl::Device d(c);
		posit_cl::Report quiet("", true);
		t.set.dot = posit_cl::probe_dots(d, quiet, -1);
		posit_cl::probe_transfers(d, quiet);
		if (d.has("cl_intel_required_subgroup_size") && d.has("cl_intel_subgroups"))
			t.set.subgroups_of_16 = bool(cl::Program(d, "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n__attribute__((intel_reqd_sub_group_size(16))) kernel __attribute__((reqd_work_group_size(16, 1, 1)))\n"
				"void f(global uint* x) { intel_sub_group_block_write(x, intel_sub_group_block_read(x)); }\n", true));
		t.set.planes = t.set.subgroups_of_16 ? Shape{ 16, 16, 2, 2, false, true, false } : Shape{ 32, 16, 4, 2, false, false, false };
		t.set.memory = std::min<std::size_t>(d.shared ? std::size_t(256) << 20 : std::size_t(1) << 30, d.info<cl_ulong>(CL_DEVICE_MAX_MEM_ALLOC_SIZE));
		Shapes(d, t.set).search(30);
		t.pinned = d.pinned;
		t.events = d.events;

		device::Session session;
		device::use_card<posit<8, 2>, posit<16, 2>>(d, t, device::Use::automatic, session);
		Steps steps;
		double time[2], alone[2];
		for (std::size_t i = 0; i < 2; ++i) {
			steps.seconds(i, 6);                              // in these every layer runs on both
			time[i] = steps.seconds(i, 12);
			// Two times of whole steps differ by more than a card may save. So the times of the layers decide, which
			// were taken side by side
			alone[i] = time[i] + session.savings[i]();
		}
		if (!session.working()) { std::printf("Card       wrong results, not used\n"); return 5; }
		std::printf("Card       %.1f ms per step with posit<8,2>, %.1f ms with posit<16,2>, every layer where it is faster\n", time[0] * 1e3, time[1] * 1e3);
		if (std::getenv("POSIT_REPORT")) session.report();
		std::ofstream f(to + ".time");
		f << time[0] << " " << time[1] << " " << alone[0] << " " << alone[1] << "\n";
		if (!f.flush() || !device::write(t, to)) return 6;
	}
	catch (const cl::Error& e) { std::printf("Card       not used: %s\n", e.what()); std::fflush(stdout); std::_Exit(7); }
	std::fflush(stdout);
	std::_Exit(0);                                        // without the cleanup of the driver
}
}

// The share of the processors that other programs use, during half a second. Linux tells it, elsewhere it is 0
double used_by_others() {
	const auto read = [](double& idle) {
		std::ifstream f("/proc/stat");
		std::string name;
		double sum = 0, x = 0;
		f >> name;
		for (int i = 0; i < 8 && f >> x; ++i) { sum += x; if (i == 3 || i == 4) idle += x; }
		return sum;
	};
	double idle_before = 0, idle_after = 0;
	const double before = read(idle_before);
	std::this_thread::sleep_for(std::chrono::milliseconds(500));
	const double all = read(idle_after) - before;
	return all > 0 ? 1 - (idle_after - idle_before) / all : 0;
}

int main(int argc, char** argv) {
	std::setvbuf(stdout, nullptr, _IOLBF, 0);
	if (argc == 6 && std::string(argv[1]) == "--try") return try_card(std::strtoul(argv[2], nullptr, 10), unsigned(std::strtoul(argv[3], nullptr, 10)), argv[4], std::string(argv[5]) == "integrated");
	if (argc == 2 && std::string(argv[1]) == "--list") {
		std::size_t found = 0;
		try { for (const cl::Candidate& c : device::cards()) { std::printf("%s, %s\n", c.name.c_str(), c.platform_name.c_str()); ++found; } }
		catch (const cl::Error& e) { std::printf("%s\n", e.what()); }
		std::fflush(stdout);
		std::_Exit(found == 0);
	}
	const bool wants_card = argc == 2 && std::string(argv[1]) == "--card";
	if (argc > 1 && !wants_card) { std::printf("posit-tune [--card | --list]\n"); return 2; }

	const double others = used_by_others();
	if (others > 0.15) std::printf("WARNING    Other programs use %.0f %% of the processor, so the choice may be wrong. Run it again when they are done: bash build.sh --tune\n", 100 * others);
	const double start = now();
	device::Tuning best;
	best.processor = device::processor_name();
	best.processors = device::processors();
	std::printf("Processor  %s, %s\n", best.processor.c_str(), vectorized::use_vectors<8, 2>() ? "with AVX2" : "without AVX2");
	{
		Steps steps;
		best.threads = best_threads(steps);
	}
	set_parallel_threads(1);                              // the other process needs the processors

	const std::string file = std::string(POSIT_TUNE_PROGRAM) + ".txt", trial = file + ".try";
	double fastest = wants_card ? std::numeric_limits<double>::infinity() : 0.95;      // for less than that a card is not worth it
	// the graphics of the processor only if no card of its own is worth it: it is slower, and that of a Ryzen computed wrong bits
	for (const bool integrated : { false, true }) for (std::size_t i = 0; i < 16 && !(integrated && !best.card.empty()); ++i) {
		std::error_code none;
		std::filesystem::remove(trial, none);
		std::filesystem::remove(trial + ".time", none);
		const int status = std::system(format_text("\"%s\" --try %zu %u \"%s\" %s", POSIT_TUNE_PROGRAM, i, best.threads, trial.c_str(), integrated ? "integrated" : "own").c_str());
		if (status == no_such_card || (status >> 8) == no_such_card) {
			if (i == 0 && !integrated) std::printf("Card       none with OpenCL\n");
			break;
		}
		if ((status >> 8) == other_kind) continue;
		device::Tuning t;
		double time[2], alone[2];
		std::ifstream f(trial + ".time");
		if (status != 0 || !(f >> time[0] >> time[1] >> alone[0] >> alone[1]) || !device::read(t, trial)) { std::printf("Card       number %zu does not work, the search goes on without it\n", i + 1); continue; }
		const double ratio = (time[0] / alone[0] + time[1] / alone[1]) / 2;
		if (ratio < fastest) { fastest = ratio; best = t; }
	}
	std::error_code none;
	std::filesystem::remove(trial, none);
	std::filesystem::remove(trial + ".time", none);
	if (!device::write(best, file)) { std::fprintf(stderr, "cannot write %s\n", file.c_str()); return 1; }
	std::printf("Fastest    %u threads %s\n", best.threads, best.card.empty() ? "of the processor alone" : ("and " + best.card).c_str());
	std::printf("Written to %s after %.0f s\n", file.c_str(), now() - start);
	return 0;
}
