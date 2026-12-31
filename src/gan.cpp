// gan.cpp: trains the GAN of the notebook with several number types, one after the other
//
//   gan <type> [<type> ...] [--channels 256] [--epochs 100] [--batches 0] [--batch 64] [--rate 0.0002] [--beta1 0.5]
//       [--loss-scale x] [--seed 42] [--fashion] [--layer-tanh] [--resume] [--no-judge] [--name x] [--output folder] [--states folder]
//
//   gan --card                fails if LibTorch cannot compute on a graphics card
//
// All types begin with the same weights and see the same images and the same noise in the same order. After every epoch
// the program writes 64 images from noise that never changes, a line in results/gan.csv, and its state: with --resume a run
// goes on after the last epoch that is complete, or begins if there is none. The states are large and only needed for this;
// --states puts them somewhere else
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include "data.hpp"
#include "gan.hpp"
#include "judge.hpp"
#include "png.hpp"
#include "separate.hpp"

#define RUN(type, make) std::unique_ptr<Gan> make(const GanOptions&);
#include "gans.inc"
#undef RUN
std::unique_ptr<Gan> make_gan_float(const GanOptions&);
bool float_card();

namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
const std::map<std::string, std::unique_ptr<Gan> (*)(const GanOptions&)>& known() {
	static const std::map<std::string, std::unique_ptr<Gan> (*)(const GanOptions&)> all = {
#define RUN(type, make) { type, make },
#include "gans.inc"
#undef RUN
#ifdef WITH_LIBTORCH
		{ "float32", make_gan_float }, { "bfloat16", make_gan_float }, { "float16", make_gan_float },
#endif
	};
	return all;
}
int usage() {
	std::printf("gan <type> [<type> ...] [--channels 256] [--epochs 100] [--batches 0] [--batch 64] [--rate 0.0002] [--beta1 0.5] [--loss-scale 1] [--seed 42] [--fashion] [--layer-tanh] [--resume] [--no-judge] [--name x] [--output folder] [--states folder]\nIn this program:");
	for (const auto& [type, make] : known()) std::printf(" %s", type.c_str());
	std::printf("\n");
	return 2;
}
std::vector<float> noise(std::uint64_t seed, std::size_t images) {
	Random r(seed);
	std::vector<float> z(images * 100);
	for (float& x : z) x = float(r.normal());
	return z;
}
[[maybe_unused]] Images all_images(const Dataset& d) {
	Images i;
	const Batch b = d.batch(0, 0, d.size());
	i.pixels = b.input;
	i.label = b.label;
	return i;
}
// 8 x 8 images, black on white. Always the same grey for the same number, so that the number types can be compared
void picture(const std::string& name, const std::vector<float>& x) {
	constexpr std::size_t edge = 30;
	std::vector<unsigned char> grey(8 * edge * 8 * edge, 200);
	for (std::size_t i = 0; i < 64; ++i) for (std::size_t r = 0; r < 28; ++r) for (std::size_t c = 0; c < 28; ++c)
		grey[(i / 8 * edge + r + 1) * 8 * edge + i % 8 * edge + c + 1] = static_cast<unsigned char>(std::lround((1.0f - std::fmin(std::fmax(x[(i * 28 + r) * 28 + c], -1.0f), 1.0f)) * 127.5f));
	write_png(name, grey, 8 * edge);
}

// The last epoch with a state, 0 if there is none. The number is part of the name, so state and number always agree
std::size_t last_state(const std::string& folder) {
	std::size_t last = 0;
	for (const auto& f : std::filesystem::directory_iterator(folder)) {
		const std::string n = f.path().filename().string();
		if (n.rfind("state_", 0) == 0) last = std::max<std::size_t>(last, std::strtoul(n.c_str() + 6, nullptr, 10));
	}
	return last;
}

int run(const GanOptions& o, const std::string& folder, const std::string& states, const std::string& name, bool resume, Dataset& train, Judge* judge) {
	const std::string id = name + "_" + std::to_string(o.channels) + "_" + o.type + "_" + std::to_string(o.seed), images = folder + "/gan_" + id, table = folder + "/gan.csv", kept = states.empty() ? images : states + "/gan_" + id, state = kept + "/state_";
	std::filesystem::create_directories(images);
	std::filesystem::create_directories(kept);
	std::printf("\nGAN %zu/%zu with %s on %s, beta1 %g, loss scale %g, seed %u\n", o.channels, o.channels / 2, o.type.c_str(), o.dataset.c_str(), o.beta1, o.scale_d, o.seed);
	const std::unique_ptr<Gan> gan = known().at(o.type)(o);
	std::size_t done = 0;
	if (resume) {
		done = last_state(kept);
		if (done > 0 && !gan->load(state + std::to_string(done))) { std::fprintf(stderr, "cannot read %s%zu\n", state.c_str(), done); return 1; }
		if (done > 0) std::printf("goes on after epoch %zu\n", done);
	}
	const std::vector<float> same = noise(999, 64);
	double all_seconds = 0;
	for (std::size_t epoch = done + 1; epoch <= o.epochs; ++epoch) {
		train.shuffle(epoch);
		Gan::Step sum;
		double seconds = 0;
		std::size_t steps = 0;
		auto told = Clock::now();
		for (std::size_t i = 0; i < train.size() && (o.batches == 0 || steps < o.batches); i += o.batch) {
			const std::size_t n = std::min(o.batch, train.size() - i);
			const std::vector<float> real = train.batch(epoch, i, n).input, z = noise((o.seed * 1000003ull + epoch) * 1000003ull + i, n);
			const auto start = Clock::now();
			const Gan::Step s = gan->step(real, z);
			seconds += since(start);
			sum.loss_d += s.loss_d; sum.loss_g += s.loss_g; sum.real += s.real; sum.fake += s.fake;
			++steps;
			if (since(told) > 20) {
				std::printf("  epoch %zu, batch %zu, Loss_D %.4f, Loss_G %.4f, D(x) %.4f, D(G(z)) %.4f, %.1f ms per batch\n", epoch, steps, s.loss_d, s.loss_g, s.real, s.fake, 1e3 * seconds / double(steps));
				std::fflush(stdout);
				told = Clock::now();
			}
		}
		all_seconds += seconds;
		for (double* const x : { &sum.loss_d, &sum.loss_g, &sum.real, &sum.fake }) *x /= double(steps);
		picture(images + "/epoch_" + std::string(epoch < 100 ? epoch < 10 ? "00" : "0" : "") + std::to_string(epoch) + ".png", gan->generate(same));
		Judge::Verdict v;
		if (judge) {
			std::vector<float> many;
			for (std::uint64_t part = 0; part < 100; ++part) { const std::vector<float> x = gan->generate(noise(5000 + part, 100)); many.insert(many.end(), x.begin(), x.end()); }
			v = (*judge)(many);
		}
		std::printf("epoch %3zu  Loss_D %.4f  Loss_G %.4f  D(x) %.4f  D(G(z)) %.4f  distance %.2f  sure %.3f  kinds %.2f  %.1f s, %.2f ms per batch  digest %016llx\n", epoch, sum.loss_d, sum.loss_g, sum.real, sum.fake, v.distance, v.sure, v.kinds,
			seconds, 1e3 * seconds / double(steps), static_cast<unsigned long long>(gan->digest()));
		std::fflush(stdout);
		const bool fresh = !std::filesystem::exists(table);
		std::ofstream f(table, std::ios::app);
		if (fresh) f << "time,name,type,dataset,channels,epoch,loss_d,loss_g,d_real,d_fake,distance,sure,kinds,seconds,batches,batch,rate,beta1,scale_d,scale_g,seed,nearest_tanh,where\n";
		char now[32];
		const std::time_t t = std::time(nullptr);
		std::strftime(now, sizeof now, "%Y-%m-%d %H:%M:%S", std::localtime(&t));
		f << now << ',' << name << ',' << o.type << ',' << o.dataset << ',' << o.channels << ',' << epoch << ',' << sum.loss_d << ',' << sum.loss_g << ',' << sum.real << ',' << sum.fake << ',' << v.distance << ',' << v.sure << ',' << v.kinds << ','
		  << seconds << ',' << steps << ',' << o.batch << ',' << o.rate << ',' << o.beta1 << ',' << o.scale_d << ',' << o.scale_g << ',' << o.seed << ',' << o.nearest_tanh << ',' << gan->where() << '\n';
		// so that a long run can go on after a break
		const std::string partly = kept + "/writing";
		if (gan->save(partly)) {
			std::error_code none;
			std::filesystem::rename(partly, state + std::to_string(epoch));
			std::filesystem::remove(state + std::to_string(epoch - 1), none);
		}
	}
	std::printf("%s: %.0f s of training\n", o.type.c_str(), all_seconds);
	if (std::getenv("POSIT_REPORT")) gan->report();
	return 0;
}
}

int main(int argc, char** argv) {
	std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef WITH_LIBTORCH
	if (argc == 2 && std::string(argv[1]) == "--card") return float_card() ? 0 : 4;
#endif
	GanOptions o;
	std::vector<std::string> types;
	std::string name = "run", folder = std::string(PROJECT_FOLDER) + "/results", states;
	bool resume = false, judged = true;
	for (int i = 1; i < argc; ++i) {
		const std::string a = argv[i];
		if (a == "--fashion") { o.dataset = "FashionMNIST"; continue; }
		if (a == "--layer-tanh") { o.nearest_tanh = false; continue; }
		if (a == "--resume") { resume = true; continue; }
		if (a == "--no-judge") { judged = false; continue; }
		if (a.rfind("--", 0) != 0) { types.push_back(a); continue; }
		if (i + 1 == argc) return usage();
		const char* const v = argv[++i];
		if (a == "--channels") o.channels = std::strtoul(v, nullptr, 10);
		else if (a == "--epochs") o.epochs = std::strtoul(v, nullptr, 10);
		else if (a == "--batches") o.batches = std::strtoul(v, nullptr, 10);
		else if (a == "--batch") o.batch = std::max(std::strtoul(v, nullptr, 10), 2ul);
		else if (a == "--rate") o.rate = std::atof(v);
		else if (a == "--beta1") o.beta1 = std::atof(v);
		else if (a == "--loss-scale") o.scale_d = o.scale_g = std::atof(v);
		else if (a == "--seed") o.seed = unsigned(std::strtoul(v, nullptr, 10));
		else if (a == "--name") name = v;
		else if (a == "--output") folder = v;
		else if (a == "--states") states = v;
		else return usage();
	}
	if (types.empty() || o.channels < 2 || o.channels % 2 != 0) return usage();
	for (const std::string& t : types) if (known().count(t) == 0) { std::fprintf(stderr, "There is no %s here\n", t.c_str()); return usage(); }
	hand_over_posits(argv, types);
	Options d;
	d.net = "gan";
	d.dataset = o.dataset;
	d.seed = o.seed;
	const std::string data = std::string(PROJECT_FOLDER) + "/data/" + o.dataset;
	Dataset train(data, d, true);
	std::unique_ptr<Judge> judge;
	(void)judged;
#ifdef WITH_LIBTORCH
	std::filesystem::create_directories(folder);
	if (judged) judge = make_judge(all_images(train), all_images(Dataset(data, d, false)), folder + "/judge_" + o.dataset + ".pt");
	if (judge) std::printf("The judge reads %.2f %% of the test images. Real images have the distance %.2f\n", 100 * judge->accuracy(), judge->real_distance());
#endif
	int failed = 0;
	for (const std::string& t : types) {
		o.type = t;
		failed += run(o, folder, states, name, resume, train, judge.get());
	}
	return failed != 0;
}
