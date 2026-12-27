#pragma once
// start.hpp: device::start<posit<8, 2>, posit<16, 2>>() at the begin of a program makes PositNN use the fastest settings
// for this computer, for layers with these posits. They come from the file that posit-tune wrote. Is there none, or is
// it from another computer or graphics driver, posit-tune runs first, once, for about a minute.
//
// POSIT_USE=cpu: without the graphics card. POSIT_USE=gpu: every layer on the card, even if that is slower.
// POSIT_THREADS=n: another number of threads
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include "layers.hpp"
#include "tuning.hpp"

namespace device {

// the graphics cards of this computer, integrated ones as well
inline std::vector<cl::Candidate> cards() {
	std::vector<cl::Candidate> found;
	for (const cl::Candidate& c : cl::candidates()) if (c.type & CL_DEVICE_TYPE_GPU) found.push_back(c);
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
	const auto known = [&] { return read(t, file) && (use == "cpu" || t.card.empty() || (card = card_is_there())); };
	const char* const threads = std::getenv("POSIT_THREADS");
	if (threads && use == "cpu") t.threads = 1;              // nothing is left to find out
	else if (!known()) {
		std::printf("No settings for this computer yet, posit-tune looks for the fastest ones\n");
		std::fflush(stdout);
		if (std::system(("\"" + std::string(POSIT_TUNE_PROGRAM) + "\"").c_str()) != 0 || !known()) {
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
	else if (use == "gpu") std::fprintf(stderr, "POSIT_USE=gpu: posit-tune chose no card. \"posit-tune --card\" takes the fastest one in any case\n");
	std::printf("Settings: %u threads, %s\n", unsigned(parallel_threads()), with_card ? ("graphics card " + t.card + (use == "gpu" ? " for every layer" : " for the layers that are faster there")).c_str() : "no graphics card");
	return session;
}
#endif

} // namespace device
