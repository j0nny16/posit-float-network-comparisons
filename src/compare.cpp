// compare.cpp: trains one network with several number types, one after the other, and writes what they reach
//
//   compare <classify|fc|conv|resnet> <type> [<type> ...] [--epochs 10] [--batches 0] [--batch 128] [--rate 0.001] [--noise 0.3]
//           [--loss-scale x] [--seed 42] [--fashion] [--cosine | --constant]
//   compare --cards      the graphics cards that posits could use in this program
//
// resnet is ResNet-20 on CIFAR-10. It lowers the rate as half a cosine over the epochs, the others keep it (--cosine, --constant).
//
// Types: posit8_2, posit16_1, ... as built (see FORMATS in CMakeLists.txt), also posit8_1-posit10_1-posit12_1 for
// forward, backward and gradient, with a fourth one for the optimizer and the loss; posit8_2_ls with the loss scale of
// the thesis; posit8_1_dls with one that follows the gradients; posit8_1_t with one scale for every tensor, a power of two; float32, bfloat16 and float16 if LibTorch was
// there; emu_mxfp4 and others, see run_rounded.cpp, if PositNN has them. All see the same start values, images and noise
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include "cifar.hpp"
#include "data.hpp"
#include "scales.hpp"
#include "separate.hpp"
#include "trainer.hpp"
#include "device/start.hpp"

#define RUN(net, type, make) std::unique_ptr<Trainer> make(const Options&);
#include "runs.inc"
#undef RUN
std::unique_ptr<Trainer> make_float(const Options&);
std::unique_ptr<Trainer> make_rounded(const Options&);

namespace {
struct Known { std::string net, type; std::unique_ptr<Trainer> (*make)(const Options&); };
const std::vector<Known>& known() {
	static const std::vector<Known> all = {
#define RUN(net, type, make) { #net, type, make },
#include "runs.inc"
#undef RUN
#ifdef WITH_LIBTORCH
		{ "classify", "float32", make_float }, { "classify", "bfloat16", make_float }, { "classify", "float16", make_float },
		{ "fc", "float32", make_float }, { "fc", "bfloat16", make_float }, { "fc", "float16", make_float },
		{ "conv", "float32", make_float }, { "conv", "bfloat16", make_float }, { "conv", "float16", make_float },
		{ "resnet", "float32", make_float }, { "resnet", "bfloat16", make_float }, { "resnet", "float16", make_float },
#endif
	};
	return all;
}
const Known* find(const std::string& net, const std::string& type) {
	for (const Known& k : known()) if (k.net == net && k.type == type) return &k;
#ifdef WITH_ROUNDED
	static const std::vector<Known> rounded = { { "classify", "emu_", make_rounded }, { "fc", "emu_", make_rounded }, { "conv", "emu_", make_rounded }, { "resnet", "emu_", make_rounded } };
	if (type.rfind("emu_", 0) == 0) for (const Known& k : rounded) if (k.net == net) return &k;
#endif
	return nullptr;
}
int usage() {
	std::printf("compare <net> <type> [<type> ...] [--epochs 10] [--batches 0] [--batch 128] [--rate 0.001] [--noise 0.3] [--loss-scale x] [--seed 42] [--fashion] [--cosine | --constant]\nIn this program:");
	std::string net;
	for (const Known& k : known()) {
		if (k.net != net) std::printf("\n  %-9s", (net = k.net).c_str());
		std::printf(" %s", k.type.c_str());
	}
	std::printf("\nposit8_<es>_ls: with the loss scale of the thesis. posit<...>_dls: with one that follows the gradients. posit<...>_t: with a scale for every tensor\n");
	return 2;
}
std::string now(const char* format) {
	const std::time_t t = std::time(nullptr);
	char s[32];
	std::strftime(s, sizeof s, format, std::localtime(&t));
	return s;
}
double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }

// the first test images: with noise, what the network makes of them, and as they were
void picture(const std::string& name, const Batch& b, const std::vector<float>& output) {
	constexpr std::size_t n = 8;
	std::ofstream f(name, std::ios::binary);
	f << "P5\n" << n * 28 << " " << 3 * 28 << "\n255\n";
	for (const std::vector<float>* x : { &b.input, &output, &b.wanted }) for (std::size_t row = 0; row < 28; ++row) for (std::size_t i = 0; i < n; ++i) for (std::size_t c = 0; c < 28; ++c)
		f.put(char(static_cast<unsigned char>(std::lround(std::fmin(std::fmax((*x)[(i * 28 + row) * 28 + c], 0.0f), 1.0f) * 255.0f))));
}

template<class Data>
int run(const Known& k, const Options& o) {
	const bool classifies = o.net == "classify" || o.net == "resnet";
	const std::string data = std::string(PROJECT_FOLDER) + "/data/" + o.dataset + (o.dataset == "CIFAR10" ? "/cifar-10-batches-bin" : "");
	Data train(data, o, true);
	const Data test(data, o, false);
	std::printf("\n%s with %s on %s, loss scale %g\n", o.net.c_str(), o.type.c_str(), o.dataset.c_str(), o.loss_scale);
	const std::unique_ptr<Trainer> trainer = k.make(o);
	const std::string id = now("%Y%m%d_%H%M%S"), folder = std::string(PROJECT_FOLDER) + "/results", table = folder + "/results.csv";
	std::filesystem::create_directories(folder + "/images");
	const auto finish = [&](std::size_t epoch, double train_loss, double seconds) {
		const auto start = std::chrono::steady_clock::now();
		double loss = 0;
		std::size_t correct = 0;
		for (std::size_t i = 0; i < test.size(); i += 1024) {
			const Batch b = test.batch(0, i, std::min<std::size_t>(1024, test.size() - i));
			const Trainer::Tested r = trainer->test(b);
			loss += r.loss;
			correct += r.correct;
			if (i == 0 && !classifies) picture(folder + "/images/" + o.net + "_" + o.dataset + "_" + o.type + "_" + std::to_string(epoch) + ".pgm", b, r.output);
		}
		loss /= double(test.size()) * (classifies ? 1.0 : 784.0);
		const double score = classifies ? 100.0 * double(correct) / double(test.size()) : -10.0 * std::log10(loss);
		std::printf("epoch %2zu  train loss %.6f  test loss %.6f  %s %.2f%s  training %.1f s, test %.1f s  digest %016llx%s\n", epoch, train_loss, loss, classifies ? "accuracy" : "PSNR", score, classifies ? " %" : " dB",
			seconds, since(start), static_cast<unsigned long long>(trainer->digest()), trainer->note().c_str());
		std::fflush(stdout);
		const bool fresh = !std::filesystem::exists(table);
		std::ofstream f(table, std::ios::app);
		if (fresh) f << "run,time,net,type,dataset,epoch,train_loss,test_loss,accuracy_or_psnr,training_seconds,rate,batch,loss_scale,noise,seed,batches\n";
		f << id << ',' << now("%Y-%m-%d %H:%M:%S") << ',' << o.net << ',' << o.type << ',' << o.dataset << ',' << epoch << ',' << train_loss << ',' << loss << ',' << score << ',' << seconds << ',' << o.rate << ',' << o.batch << ','
		  << o.loss_scale << ',' << o.noise << ',' << o.seed << ',' << o.batches << '\n';
	};
	finish(0, NAN, 0);
	for (std::size_t epoch = 1; epoch <= o.epochs; ++epoch) {
		if (o.cosine) trainer->set_rate(o.rate * 0.5 * (1 + std::cos(3.141592653589793 * double(epoch - 1) / double(o.epochs))));
		train.shuffle(epoch);
		double sum = 0, seconds = 0;
		std::size_t seen = 0, steps = 0;
		auto told = std::chrono::steady_clock::now();
		for (std::size_t i = 0; i < train.size() && (o.batches == 0 || steps < o.batches); i += o.batch) {
			const Batch b = train.batch(epoch, i, std::min(o.batch, train.size() - i));
			const auto start = std::chrono::steady_clock::now();
			sum += trainer->train(b) * double(b.size());
			seconds += since(start);
			seen += b.size();
			++steps;
			if (since(told) > 10) {
				std::printf("  epoch %zu, %5zu images, loss %.6f, %.1f ms per batch\n", epoch, seen, sum / double(seen), 1e3 * seconds / double(steps));
				std::fflush(stdout);
				told = std::chrono::steady_clock::now();
			}
		}
		finish(epoch, sum / double(seen), seconds);
	}
	if (std::getenv("POSIT_REPORT")) trainer->report();
	return 0;
}
}

int main(int argc, char** argv) {
	if (argc == 2 && std::string(argv[1]) == "--cards") return device::list_cards() == 0;
	Options o;
	std::vector<std::string> types;
	bool scale_given = false;
	int cosine = -1;                                     // -1: as the network has it
	for (int i = 1; i < argc; ++i) {
		const std::string a = argv[i];
		if (a == "--fashion") { o.dataset = "FashionMNIST"; continue; }
		if (a == "--cosine" || a == "--constant") { cosine = a == "--cosine"; continue; }
		if (a.rfind("--", 0) != 0) { if (o.net.empty()) o.net = a; else types.push_back(a); continue; }
		if (i + 1 == argc) return usage();
		const char* const v = argv[++i];
		if (a == "--epochs") o.epochs = std::strtoul(v, nullptr, 10);
		else if (a == "--batches") o.batches = std::strtoul(v, nullptr, 10);
		else if (a == "--batch") o.batch = std::max(std::strtoul(v, nullptr, 10), 1ul);
		else if (a == "--rate") o.rate = std::atof(v);
		else if (a == "--noise") o.noise = std::atof(v);
		else if (a == "--seed") o.seed = unsigned(std::strtoul(v, nullptr, 10));
		else if (a == "--loss-scale") { o.loss_scale = std::atof(v); scale_given = true; }
		else return usage();
	}
	if (types.empty()) return usage();
	if (o.net == "resnet") o.dataset = "CIFAR10";
	o.cosine = cosine < 0 ? o.net == "resnet" : cosine == 1;
	std::vector<std::pair<const Known*, Options>> jobs;
	for (const std::string& type : types) {
		Options mine = o;
		mine.type = type;
		const auto ends = [&type](const std::string& e) { return type.rfind("posit", 0) == 0 && type.size() > e.size() && type.compare(type.size() - e.size(), e.size(), e) == 0; };
		const bool scaled = ends("_ls");
		mine.tensor_scale = ends("_t"); mine.dynamic_loss_scale = ends("_dls");
		const std::string plain = type.substr(0, type.size() - (scaled ? 3 : mine.dynamic_loss_scale ? 4 : mine.tensor_scale ? 2 : 0));
		const Known* const found = find(o.net, plain);
		if (found == nullptr) { std::fprintf(stderr, "There is no %s for %s here\n", type.c_str(), o.net.c_str()); return usage(); }
		if (scaled && !scale_given) {
			mine.loss_scale = plain.rfind("posit8_", 0) == 0 ? loss_scale_of(o.net, o.dataset, unsigned(std::atoi(plain.c_str() + 7))) : 0;
			if (mine.loss_scale == 0) { std::fprintf(stderr, "The thesis has no loss scale for %s with %s on %s: use --loss-scale\n", o.net.c_str(), plain.c_str(), o.dataset.c_str()); return 2; }
		}
		jobs.emplace_back(found, mine);
	}
	hand_over_posits(argv, types);
	for (const auto& [k, options] : jobs) {
		if (options.net == "resnet") run<Cifar>(*k, options);
		else run<Dataset>(*k, options);
	}
	return 0;
}
