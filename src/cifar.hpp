#pragma once
// cifar.hpp: CIFAR-10 in batches, with the same methods as Dataset in data.hpp. The training images are moved by up to
// 4 pixels, with black where nothing is left, and mirrored with a chance of one half, as in He et al. 2016. Order, moves
// and mirrors depend on the seed and on nothing else
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>
#include "start_values.hpp"
#include "trainer.hpp"

class Cifar {
public:
	static constexpr std::size_t side = 32, pixels = 3 * side * side;
	Cifar(const std::string& folder, const Options& o, bool training) : seed(o.seed), training_(training) {
		for (int part = 1; part <= (training ? 5 : 1); ++part) {
			const std::vector<unsigned char> all = file(folder + (training ? "/data_batch_" + std::to_string(part) : std::string("/test_batch")) + ".bin");
			if (all.size() % (pixels + 1) != 0) stop(folder + " holds something else than CIFAR-10 in binary form");
			for (std::size_t i = 0; i < all.size(); i += pixels + 1) {
				labels.push_back(all[i]);
				images.insert(images.end(), all.begin() + long(i) + 1, all.begin() + long(i + pixels + 1));
			}
		}
		// the mean and the deviation of each colour over the training images
		const float mean[3] = { 0.4914f, 0.4822f, 0.4465f }, deviation[3] = { 0.2470f, 0.2435f, 0.2616f };
		for (int c = 0; c < 3; ++c) for (int i = 0; i < 256; ++i) value[c][i] = (float(i) / 255.0f - mean[c]) / deviation[c];
		order.resize(labels.size());
		std::iota(order.begin(), order.end(), std::size_t(0));
	}
	std::size_t size() const { return labels.size(); }
	void shuffle(std::size_t epoch) {
		std::iota(order.begin(), order.end(), std::size_t(0));
		Random r(seed * 1000003ull + epoch);
		for (std::size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[r.below(i)]);
	}
	Batch batch(std::size_t epoch, std::size_t first, std::size_t n) const {
		Batch b;
		b.channels = 3;
		b.side = side;
		b.input.resize(n * pixels);
		b.label.resize(n);
		Random r((epoch + 1) * 7919ull * 1000003ull + first * 31ull + seed);
		for (std::size_t i = 0; i < n; ++i) {
			const std::size_t k = order[first + i];
			b.label[i] = labels[k];
			const unsigned char* const from = images.data() + k * pixels;
			float* const to = b.input.data() + i * pixels;
			if (!training_) {
				for (std::size_t c = 0; c < 3; ++c) for (std::size_t p = 0; p < side * side; ++p) to[c * side * side + p] = value[c][from[c * side * side + p]];
				continue;
			}
			const long dy = long(r.below(9)) - 4, dx = long(r.below(9)) - 4;
			const bool mirror = r.below(2) == 1;
			for (std::size_t c = 0; c < 3; ++c) for (long y = 0; y < long(side); ++y) for (long x = 0; x < long(side); ++x) {
				const long sy = y + dy, sx0 = x + dx, sx = mirror ? long(side) - 1 - sx0 : sx0;
				const bool inside = sy >= 0 && sy < long(side) && sx0 >= 0 && sx0 < long(side);
				to[(c * side + std::size_t(y)) * side + std::size_t(x)] = value[c][inside ? from[(c * side + std::size_t(sy)) * side + std::size_t(sx)] : 0];
			}
		}
		return b;
	}
private:
	[[noreturn]] static void stop(const std::string& what) { std::fprintf(stderr, "%s\n", what.c_str()); std::exit(2); }
	static std::vector<unsigned char> file(const std::string& name) {
		std::FILE* const f = std::fopen(name.c_str(), "rb");
		if (f == nullptr) stop("cannot open " + name + ", see tools/fetch.sh");
		std::vector<unsigned char> all, part(1 << 20);
		for (std::size_t n; (n = std::fread(part.data(), 1, part.size(), f)) > 0;) all.insert(all.end(), part.begin(), part.begin() + long(n));
		std::fclose(f);
		return all;
	}
	std::vector<unsigned char> images, labels;
	std::vector<std::size_t> order;
	float value[3][256];
	unsigned long long seed;
	bool training_;
};
