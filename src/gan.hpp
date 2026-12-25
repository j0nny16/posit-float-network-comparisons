#pragma once
// gan.hpp: a GAN with its two optimizers, whatever it computes with
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct GanOptions {
	std::string type, dataset = "MNIST";
	std::size_t channels = 256;                          // of the generator; the discriminator has half as many
	std::size_t epochs = 100, batches = 0, batch = 64;
	double rate = 2e-4, beta1 = 0.5, scale_d = 1, scale_g = 1;
	bool nearest_tanh = true;
	unsigned seed = 42;
};

class Gan {
public:
	virtual ~Gan() = default;
	// the means over a batch: both losses, and how real the discriminator finds real and generated images, before its step
	struct Step { double loss_d = 0, loss_g = 0, real = 0, fake = 0; };
	// One iteration of the notebook. real: images one after the other, noise: 100 numbers for each
	virtual Step step(const std::vector<float>& real, const std::vector<float>& noise) = 0;
	virtual std::vector<float> generate(const std::vector<float>& noise) = 0;
	virtual std::uint64_t digest() = 0;
	virtual bool save(const std::string&) { return false; }
	virtual bool load(const std::string&) { return false; }
	virtual std::string where() const = 0;               // what computes it: threads, card
	virtual void report() const {}
};
