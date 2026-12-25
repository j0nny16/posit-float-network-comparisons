#pragma once
// data.hpp: MNIST or Fashion-MNIST in batches. Order and noise depend on the seed and on nothing else, so that all
// number types see the same images
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>
#include "start_values.hpp"
#include "trainer.hpp"

class Dataset {
public:
	// for the classifier the pixels get the mean 0 and the deviation 1, for the GAN they go from -1 to 1, for the
	// autoencoders they stay in 0 .. 1
	Dataset(const std::string& folder, const Options& o, bool training)
		: images(file(folder + (training ? "/train" : "/t10k") + "-images-idx3-ubyte", 16)), labels(file(folder + (training ? "/train" : "/t10k") + "-labels-idx1-ubyte", 8)),
		  noisy(o.net != "classify" && o.net != "gan"), noise(o.noise), seed(o.seed), training_(training) {
		if (images.size() != labels.size() * 784 || labels.empty()) stop(folder + " holds something else than 28 x 28 images with labels");
		const bool fashion = o.dataset == "FashionMNIST";
		const float mean = o.net == "gan" ? 0.5f : noisy ? 0.0f : fashion ? 0.2860f : 0.1307f, deviation = o.net == "gan" ? 0.5f : noisy ? 1.0f : fashion ? 0.3530f : 0.3081f;
		for (int i = 0; i < 256; ++i) value[i] = (float(i) / 255.0f - mean) / deviation;
		order.resize(labels.size());
		std::iota(order.begin(), order.end(), std::size_t(0));
	}
	std::size_t size() const { return labels.size(); }
	// a new order of the training images
	void shuffle(std::size_t epoch) {
		std::iota(order.begin(), order.end(), std::size_t(0));
		Random r(seed * 1000003ull + epoch);
		for (std::size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[r.below(i)]);
	}
	Batch batch(std::size_t epoch, std::size_t first, std::size_t n) const {
		Batch b;
		b.input.resize(n * 784);
		b.label.resize(n);
		for (std::size_t i = 0; i < n; ++i) {
			const std::size_t k = order[first + i];
			b.label[i] = labels[k];
			for (std::size_t p = 0; p < 784; ++p) b.input[i * 784 + p] = value[images[k * 784 + p]];
		}
		if (!noisy) return b;
		b.wanted = b.input;
		// the test images have the same noise in every epoch
		Random r((training_ ? (epoch + 1) * 7919ull : 0ull) * 1000003ull + first * 31ull + seed);
		for (float& x : b.input) x += float(noise * r.normal());
		return b;
	}
private:
	[[noreturn]] static void stop(const std::string& what) { std::fprintf(stderr, "%s\n", what.c_str()); std::exit(2); }
	static std::vector<unsigned char> file(const std::string& name, std::size_t header) {
		std::FILE* const f = std::fopen(name.c_str(), "rb");
		if (f == nullptr) stop("cannot open " + name + ", see build.sh");
		std::vector<unsigned char> all, part(1 << 20);
		for (std::size_t n; (n = std::fread(part.data(), 1, part.size(), f)) > 0;) all.insert(all.end(), part.begin(), part.begin() + long(n));
		std::fclose(f);
		if (all.size() < header) stop(name + " is too short");
		all.erase(all.begin(), all.begin() + long(header));
		return all;
	}
	std::vector<unsigned char> images, labels;
	std::vector<std::size_t> order;
	float value[256];
	bool noisy;
	double noise;
	unsigned long long seed;
	bool training_;
};
