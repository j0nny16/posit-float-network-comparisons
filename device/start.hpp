#pragma once
// start.hpp: device::start<posit<8, 2>, posit<16, 2>>() at the begin of a program makes PositNN use the fastest settings
// for this computer, for layers with these posits. They come from the file that posit-tune wrote. Is there none, or is
// it from another computer or graphics driver, posit-tune runs first, once, for about a minute.
//
// POSIT_USE=cpu: without the graphics card. POSIT_USE=gpu: every layer on the card, even if that is slower.
// POSIT_THREADS=n: another number of threads
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>
#include "layers.hpp"
#include "tuning.hpp"

namespace device {

// The graphics in the Ryzen 7000 computed wrong bits with some kernels that are right on other cards. The cause is unknown
inline bool computes_wrong(const std::string& name) { return name.rfind("gfx1036", 0) == 0; }

// the graphics cards of this computer, integrated ones as well. Those that compute wrong bits only if a test asks for every one
inline std::vector<cl::Candidate> cards(bool every = false) {
	std::vector<cl::Candidate> found;
	for (const cl::Candidate& c : cl::candidates()) if ((c.type & CL_DEVICE_TYPE_GPU) && (every || !computes_wrong(c.name))) found.push_back(c);
	return found;
}

// what this program sees, which may be less than posit-tune: other libraries in it can hide the driver. Returns their number
inline std::size_t list_cards() {
	std::size_t found = 0;
	try { for (const cl::Candidate& c : cards()) { std::printf("Card       %s, %s, driver %s\n", c.name.c_str(), c.platform_name.c_str(), cl::text_of(c.id, CL_DRIVER_VERSION).c_str()); ++found; } }
	catch (const cl::Error& e) { std::printf("%s\n", e.what()); }
	if (found == 0) std::printf("Card       none with OpenCL\n");
	std::ifstream maps("/proc/self/maps");
	std::set<std::string> files;
	for (std::string line; std::getline(maps, line);)
		for (const char* part : { "libhsa-runtime", "libamd_comgr", "libamdocl", "libamdhip", "libOpenCL" })
			if (line.find(part) != std::string::npos) files.insert(line.substr(line.find('/')));
	for (const std::string& f : files) std::printf("Loaded     %s\n", f.c_str());
	std::fflush(stdout);
	return found;
}

struct Session {
	Tuning tuning;
	std::vector<std::function<void()>> reports;           // of the layers of every posit type
	std::vector<std::function<bool()>> checks;
	std::vector<std::function<double()>> savings;         // see Layers::saved()
	void report() const { for (const auto& r : reports) r(); }
	bool working() const { return std::all_of(checks.begin(), checks.end(), [](const auto& c) { return c(); }); }
};

template<class P> inline constexpr bool on_cards = false;
template<unsigned nbits, unsigned es> inline constexpr bool on_cards<sw::universal::posit<nbits, es>> = (nbits == 8 || nbits == 16 || nbits == 32) && es <= 4 && vectorized::has_products<nbits, es>;

template<unsigned nbits, unsigned es> void use_card(const cl::Device& d, const Tuning& t, Use use, Session& s, sw::universal::posit<nbits, es>*) {
	if (vectorized::accelerator<nbits, es> != nullptr) return;
	// never deleted: some drivers are gone already when a program ends
	Layers<nbits, es>* const layers = new Layers<nbits, es>(d, t.set, use);
	vectorized::accelerator<nbits, es> = layers;
	s.reports.push_back([layers] { layers->report(); });
	s.checks.push_back([layers] { return layers->working(); });
	s.savings.push_back([layers] { return layers->saved(); });
}
template<class... Posits> void use_card(const cl::Device& d, const Tuning& t, Use use, Session& s) {
	([&] { if constexpr (on_cards<Posits>) use_card(d, t, use, s, static_cast<Posits*>(nullptr)); }(), ...);
}

#ifdef POSIT_TUNE_PROGRAM
template<class... Posits> Session& start() {
	static Session session;
	const char* const wish = std::getenv("POSIT_USE");
	const std::string use = wish ? wish : "auto", file = std::string(POSIT_TUNE_PROGRAM) + ".txt";
	if (use != "auto" && use != "cpu" && use != "gpu") { std::fprintf(stderr, "POSIT_USE is auto, cpu or gpu\n"); std::exit(2); }
	Tuning t;
	const auto card_is_there = [&]() -> std::optional<cl::Candidate> {
		try {
			for (const cl::Candidate& c : cards()) if (c.name == t.card && c.platform_name == t.platform && cl::text_of(c.id, CL_DRIVER_VERSION) == t.driver) return c;
		}
		catch (const cl::Error&) {}
		return {};
	};
	std::optional<cl::Candidate> card;
	// The file fits, but this program sees no such card, while posit-tune still does: a library here hides it. To tune anew
	// would only replace good settings
	const auto hidden = [&] {
		if (use == "cpu" || !read(t, file) || t.card.empty()) return false;
		try { for (const cl::Candidate& c : cards()) if (c.name == t.card) return false; }       // another driver
		catch (const cl::Error&) {}
		FILE* const list = popen(("\"" + std::string(POSIT_TUNE_PROGRAM) + "\" --list").c_str(), "r");
		if (list == nullptr) return false;
		bool there = false;
		char line[512];
		while (std::fgets(line, sizeof line, list)) there |= std::string(line) == t.card + ", " + t.platform + "\n";
		pclose(list);
		return there;
	};
	const auto known = [&] { return read(t, file) && (use == "cpu" || t.card.empty() || (card = card_is_there())); };
	const char* const threads = std::getenv("POSIT_THREADS");
	if (threads && use == "cpu") t.threads = 1;              // nothing is left to find out
	else {
		bool ready = known(), no_view = !ready && hidden();
		if (!ready && !no_view) {
			std::printf("No settings for this computer yet, posit-tune looks for the fastest ones\n");
			std::fflush(stdout);
			if (std::system(("\"" + std::string(POSIT_TUNE_PROGRAM) + "\"").c_str()) == 0) { ready = known(); no_view = !ready && hidden(); }
		}
		if (no_view) std::fprintf(stderr, "posit-tune finds the card %s, but this program does not see it: a library in it hides the card, probably LibTorch. See tools/try-card.sh\n", t.card.c_str());
		else if (!ready) {
			std::fprintf(stderr, "posit-tune failed: the processor computes, with all threads\n");
			t = Tuning();
			t.threads = processors();
		}
	}
	if (threads) t.threads = unsigned(std::max(std::atoi(threads), 1));
	set_parallel_threads(t.threads);
	session.tuning = t;
	bool with_card = false;
	if (use != "cpu" && card) {
		try {
			cl::Device* const d = new cl::Device(*card);
			d->pinned = t.pinned;
			d->events = t.events;
			use_card<Posits...>(*d, t, use == "gpu" ? Use::always : Use::automatic, session);
			with_card = true;
		}
		catch (const cl::Error& e) { std::fprintf(stderr, "Without the graphics card: %s\n", e.what()); }
	}
	if (use == "gpu" && !with_card) {
		std::fprintf(stderr, "POSIT_USE=gpu: there is no card to use. If posit-tune found one but did not choose it, \"posit-tune --card\" does\n");
		std::exit(3);
	}
	std::printf("Settings: %u threads, %s\n", unsigned(parallel_threads()), with_card ? ("graphics card " + t.card + (use == "gpu" ? " for every layer" : " for the layers that are faster there")).c_str() : "no graphics card");
	return session;
}
#endif

} // namespace device
