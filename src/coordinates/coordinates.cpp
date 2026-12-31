// coordinates.cpp: trains networks that map coordinates to a value, in posits and floats with the same code:
// pictures with sine activations (SIREN), and differential equations (PINN). See problems.hpp and network.hpp
//
//   coordinates <image|heat|plate|convection|burgers|helmholtz|reaction> <type> [<type> ...] [options]
//
//   type: one format for all roles, or <forward>-<backward>-<gradient>-<optimizer>. Without arguments the program lists them
//   --points n        per side of the grid of points                                  64 for a picture, otherwise 51
//   --width n --layers n   of the hidden layers                                       64 and 3, otherwise 32 and 3
//   --sine --tanh     the activation                                                  sine for a picture, otherwise tanh
//   --wide-ends       the first and the last layer compute in the format of the optimizer
//   --scale x         a power of two that goes from omega to the weights, see network.hpp   1
//   --omega x         factor in the sine                                              30 for a picture, otherwise 1
//   --adam n --rate x --lbfgs n     steps of Adam, then of L-BFGS                     1000 0.001 0, otherwise 0 0.001 2000
//                     the rate of Adam falls to a hundredth of x, along a cosine
//   --coefficient x   a or b of the equation                                          that of problems.hpp
//   --border x        weight of the edges in the loss                                 1
//   --picture file    a binary PGM instead of the test picture
//   --seed n          of the first weights                                            42
//   --report n        writes a line every n steps                                     100
//   --save n          saves the state every n seconds                                 60
//   --threads n --output folder --name x
//
// Every run has files of its own in the folder results/coordinates: a table, its state, and at the end a picture of what the
// network learned. The same call goes on where it was stopped or killed, with the same bits, and skips what is complete.
// On SIGTERM and SIGINT the state is saved at once, and the program returns 75.
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <unistd.h>
#include <fcntl.h>
#include <positnn/utils/parallel.hpp>
#include "lbfgs.hpp"
#include "png.hpp"
#include "problems.hpp"

namespace {
namespace fs = std::filesystem;
volatile std::sig_atomic_t stop = 0;

struct Options {
	ProblemOptions problem;
	Shape shape;
	std::uint64_t adam = 0, lbfgs = 0, report = 100;
	double rate = 1e-3, save = 60;
	unsigned seed = 42;
	std::string output = std::string(PROJECT_FOLDER) + "/results/coordinates", name;
};

void keep(const fs::path& file) {                        // until it is on the disk
	const int f = ::open(file.c_str(), O_RDONLY);
	if (f >= 0) { ::fsync(f); ::close(f); }
}

// 0: complete, 75: stopped
int run(const Options& o, const std::string& type) {
	const Roles roles = Roles::parse(type);
	const Numbers& O = *roles.optimizer;
	Problem problem(o.problem);
	Network net(roles, o.shape);
	std::ostringstream text;
	text.precision(17);
	text << "problem=" << problem.name << " points=" << problem.edge << " coefficient=" << o.problem.coefficient << " border=" << o.problem.border << " picture=" << (o.problem.picture.empty() ? "none" : fs::path(o.problem.picture).filename().string())
		<< " activation=" << (o.shape.activation == Activation::sine ? "sine" : "tanh") << (o.shape.wide_ends ? " ends=wide" : "") << (o.shape.scale != 1 ? " scale=" + std::to_string(int(o.shape.scale)) : "") << " omega=" << o.shape.omega << " width=" << o.shape.width << " layers=" << o.shape.hidden << " adam=" << o.adam << " rate=" << o.rate << " lbfgs=" << o.lbfgs << " seed=" << o.seed << " roles=" << roles.name();
	const std::string configuration = text.str();
	const std::string id = (o.name.empty() ? "" : o.name + "_") + problem.name + "_" + type + (o.shape.wide_ends ? "_ends" : "") + (o.shape.scale != 1 ? "_x" + std::to_string(int(o.shape.scale)) : "") + "_" + std::to_string(o.shape.width) + "x" + std::to_string(o.shape.hidden) + "_" + std::to_string(o.seed);
	const fs::path folder = o.output, table = folder / (id + ".csv"), state = folder / (id + ".state");
	fs::create_directories(folder);

	Array weight(O, net.size()), mean(O, net.size()), square(O, net.size()), gradient;
	weight.assign(net.start(o.seed));
	Lbfgs lbfgs(O, net.size());
	std::uint64_t adam_steps = 0;
	double powers[2] = { 1, 1 }, before = 0, loss = 0;

	std::string text_of_table = "# " + configuration + "\nphase,step,evaluations,loss,score,seconds\n";
	if (std::ifstream old(table); old) {
		std::string first, line, last;
		std::getline(old, first);
		while (std::getline(old, line)) if (!line.empty()) last = line;
		if (first != "# " + configuration) throw std::invalid_argument(table.string() + " belongs to a run with other options. Choose another --name");
		if (last.starts_with("end")) { std::printf("%s: complete, %s\n", id.c_str(), last.c_str()); return 0; }
	}
	if (std::ifstream in(state, std::ios::binary); in) {
		std::string first;
		std::getline(in, first);
		if (first != configuration) throw std::invalid_argument(state.string() + " belongs to a run with other options");
		read_value(in, adam_steps); read_value(in, powers); read_value(in, before); read_value(in, loss);
		std::uint64_t n = 0;
		read_value(in, n);
		if (n > (1u << 28)) throw std::runtime_error(state.string() + " is damaged");
		text_of_table.resize(n);
		in.read(text_of_table.data(), std::streamsize(n));
		read_array(in, O, weight); read_array(in, O, mean); read_array(in, O, square);
		if (weight.size() != net.size()) throw std::runtime_error(state.string() + " does not fit");
		lbfgs.read(in);
		std::printf("%s: goes on after %llu steps\n", id.c_str(), static_cast<unsigned long long>(adam_steps + lbfgs.steps));
	}
	// the table as it was when the state was saved: the file may be newer, or older if the two were copied one after the other
	std::ofstream(table) << text_of_table;

	const auto start = std::chrono::steady_clock::now();
	const auto seconds = [&] { return before + std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
	std::ofstream lines(table, std::ios::app);
	std::vector<double> seen;
	double score = 0;
	const auto report = [&](const char* phase) {
		score = problem.judge(net, weight, seen);
		char line[200];
		std::snprintf(line, sizeof line, "%s,%llu,%llu,%.9g,%.6g,%.1f\n", phase, static_cast<unsigned long long>(adam_steps + lbfgs.steps), static_cast<unsigned long long>(adam_steps + lbfgs.evaluations), loss, score, seconds());
		lines << line << std::flush;
		text_of_table += line;
	};
	double saved = seconds();
	const auto save = [&] {
		const fs::path part = state.string() + ".new";
		std::ofstream out(part, std::ios::binary);
		out << configuration << '\n';
		write_value(out, adam_steps); write_value(out, powers); write_value(out, seconds()); write_value(out, loss);
		write_value(out, std::uint64_t(text_of_table.size()));
		out << text_of_table;
		write_array(out, weight); write_array(out, mean); write_array(out, square);
		lbfgs.write(out);
		out.close();
		if (!out) throw std::runtime_error("Cannot write " + part.string());
		keep(table); keep(part);
		fs::rename(part, state);
		saved = seconds();
	};
	const Lbfgs::Function function = [&](const Array& w, Array& g) { return problem.loss(net, w, g); };
	bool finite = true;
	while (finite && (adam_steps < o.adam || (lbfgs.steps < o.lbfgs && !lbfgs.ended))) {
		if (stop || seconds() - saved > o.save) save();
		if (stop) { std::printf("%s: stopped after %llu steps\n", id.c_str(), static_cast<unsigned long long>(adam_steps + lbfgs.steps)); return 75; }
		const bool adam = adam_steps < o.adam;
		if (adam) {
			loss = function(weight, gradient);
			const double part = 0.5 + 0.5 * std::cos(std::numbers::pi * double(adam_steps) / double(o.adam));
			O.adam({ o.rate * (0.01 + 0.99 * part) }, powers, net.size(), gradient.at(), mean.at(), square.at(), weight.at());
			++adam_steps;
		}
		else { lbfgs.step(weight, function); loss = lbfgs.loss; }
		finite = std::isfinite(loss);
		if ((adam_steps + lbfgs.steps) % o.report == 0) report(adam ? "adam" : "lbfgs");
	}
	report("end");
	lines.close();
	if (!lines) throw std::runtime_error("Cannot write " + table.string());
	keep(table);
	std::vector<unsigned char> grey;
	double least = -1, most = 1;
	if (!problem.is_picture()) { least = *std::min_element(problem.exact.begin(), problem.exact.end()); most = *std::max_element(problem.exact.begin(), problem.exact.end()); }
	for (const double v : seen) grey.push_back(v == v ? static_cast<unsigned char>(std::lround(255 * std::clamp((v - least) / (most - least), 0.0, 1.0))) : 0);
	write_png((folder / (id + ".png")).string(), grey, problem.edge);
	fs::remove(state);
	std::printf("%-44s %6llu steps%s  loss %.3e  %s %.4g  %.1f s  weights %016llx\n", id.c_str(), static_cast<unsigned long long>(adam_steps + lbfgs.steps), !finite ? " (not a number)" : lbfgs.ended ? " (no lower loss found)" : "",
		loss, problem.is_picture() ? "PSNR in dB" : "relative error", score, seconds(), static_cast<unsigned long long>(weight.digest()));
	std::fflush(stdout);
	return 0;
}
}

int main(int argc, char** argv) try {
	std::vector<std::string> a(argv + 1, argv + argc), types;
	if (a.size() < 2) {
		std::printf("coordinates <image|heat|plate|convection|burgers|helmholtz|reaction> <type> [<type> ...] [options], see src/coordinates/coordinates.cpp\nA type is one of these formats, or four of them for forward-backward-gradient-optimizer:\n");
		for (const std::string& n : names_of_numbers()) std::printf("  %s\n", n.c_str());
		return 2;
	}
	Options o;
	o.problem.name = a[0];
	const bool image = a[0] == "image";
	o.problem.points = image ? 64 : 51;
	o.shape.width = image ? 64 : 32;
	o.shape.activation = image ? Activation::sine : Activation::tanh;
	o.shape.omega = image ? 30 : 1;
	(image ? o.adam : o.lbfgs) = image ? 1000 : 2000;
	const char* const wanted = std::getenv("POSIT_THREADS");
	std::size_t threads = wanted ? std::size_t(std::max(1, std::atoi(wanted))) : std::max(1u, std::thread::hardware_concurrency() / 2);
	for (std::size_t i = 1; i < a.size(); ++i) {
		const std::string& s = a[i];
		if (!s.starts_with("--")) { types.push_back(s); continue; }
		if (s == "--wide-ends") { o.shape.wide_ends = true; continue; }
		if (s == "--sine") { o.shape.activation = Activation::sine; continue; }
		if (s == "--tanh") { o.shape.activation = Activation::tanh; continue; }
		if (++i == a.size()) throw std::invalid_argument(s + " needs a value");
		const std::string& v = a[i];
		if (s == "--points") o.problem.points = std::stoul(v);
		else if (s == "--width") o.shape.width = std::stoul(v);
		else if (s == "--layers") o.shape.hidden = std::stoul(v);
		else if (s == "--omega") o.shape.omega = std::stod(v);
		else if (s == "--scale") o.shape.scale = std::stod(v);
		else if (s == "--adam") o.adam = std::stoull(v);
		else if (s == "--rate") o.rate = std::stod(v);
		else if (s == "--lbfgs") o.lbfgs = std::stoull(v);
		else if (s == "--coefficient") o.problem.coefficient = std::stod(v);
		else if (s == "--border") o.problem.border = std::stod(v);
		else if (s == "--picture") o.problem.picture = v;
		else if (s == "--seed") o.seed = unsigned(std::stoul(v));
		else if (s == "--report") o.report = std::max(1ull, std::stoull(v));
		else if (s == "--save") o.save = std::stod(v);
		else if (s == "--threads") threads = std::stoul(v);
		else if (s == "--output") o.output = v;
		else if (s == "--name") o.name = v;
		else throw std::invalid_argument("There is no option " + s);
	}
	o.shape.first_omega = o.shape.omega;
	if (o.shape.width == 0 || o.shape.hidden == 0) throw std::invalid_argument("At least one hidden layer with one neuron");
	set_parallel_threads(threads);
	std::signal(SIGTERM, [](int) { stop = 1; });
	std::signal(SIGINT, [](int) { stop = 1; });
	for (const std::string& type : types) if (const int result = run(o, type)) return result;
	return 0;
}
catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
