#pragma once
// tuning.hpp: the fastest settings for a computer, as posit-tune finds and writes them, one name and value per line
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include "settings.hpp"

namespace device {

struct Tuning {
	static constexpr int version = 1;                     // to be raised when old files no longer fit
	std::string processor;                                // the file belongs to this one
	unsigned processors = 0, threads = 0;
	std::string card, platform, driver;                   // empty: the processor alone is faster
	posit_cl::Settings set;
	bool pinned = true, events = true;
};

inline unsigned processors() { return std::max(std::thread::hardware_concurrency(), 1u); }
inline std::string processor_name() {
	std::ifstream f("/proc/cpuinfo");
	for (std::string line; std::getline(f, line);) {
		if (line.rfind("model name", 0) != 0 || line.find(':') == std::string::npos) continue;
		line.erase(0, line.find(':') + 1);
		return line.erase(0, line.find_first_not_of(' '));
	}
	return "unknown";
}

inline bool write(const Tuning& t, const std::string& file) {
	{
		std::ofstream f(file + ".new");
		f << "version " << Tuning::version << "\nprocessor " << t.processor << "\nprocessors " << t.processors << "\nthreads " << t.threads << "\n";
		if (!t.card.empty())
			f << "card " << t.card << "\nplatform " << t.platform << "\ndriver " << t.driver << "\ndot " << t.set.dot << "\nsubgroups " << t.set.subgroups_of_16 << "\nplanes " << t.set.planes.text()
			  << "\none_plane " << t.set.one_plane.text() << "\nsettle_lanes " << t.set.settle_lanes << "\nmemory " << t.set.memory << "\npinned " << t.pinned << "\nevents " << t.events << "\n";
		if (!f.flush()) return false;
	}
	return std::rename((file + ".new").c_str(), file.c_str()) == 0;
}

// false if there is no such file, or if it is broken or from another computer
inline bool read(Tuning& t, const std::string& file) {
	std::ifstream f(file);
	Tuning r;
	int version = 0;
	for (std::string line; std::getline(f, line);) {
		const std::size_t space = line.find(' ');
		if (space == std::string::npos) return false;
		const std::string name = line.substr(0, space), value = line.substr(space + 1);
		std::istringstream in(value);
		if (name == "version") in >> version;
		else if (name == "processor") r.processor = value;
		else if (name == "processors") in >> r.processors;
		else if (name == "threads") in >> r.threads;
		else if (name == "card") r.card = value;
		else if (name == "platform") r.platform = value;
		else if (name == "driver") r.driver = value;
		else if (name == "dot") in >> r.set.dot;
		else if (name == "subgroups") in >> r.set.subgroups_of_16;
		else if (name == "planes") { if (!posit_cl::parse(value, r.set.planes)) return false; }
		else if (name == "one_plane") { if (!posit_cl::parse(value, r.set.one_plane)) return false; }
		else if (name == "settle_lanes") in >> r.set.settle_lanes;
		else if (name == "memory") in >> r.set.memory;
		else if (name == "pinned") in >> r.pinned;
		else if (name == "events") in >> r.events;
		else return false;
		if (!in) return false;
	}
	if (version != Tuning::version || r.threads == 0 || r.processors != processors() || r.processor != processor_name()) return false;
	t = r;
	return true;
}

} // namespace device
