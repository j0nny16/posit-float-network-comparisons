// run_rounded.cpp: the same networks in float32, with the operands of all matrix products rounded to MX, NVFP4 or posits.
// Needs positnn/rounded of PositNN. This emulates formats, so its times say nothing about them.
//
// Types: emu_<weights>-<activations>-<gradients>, or emu_<one format for all>, with the names of rounded/formats.hpp,
// or bfloat16 and float16 (rounded to nearest, with subnormals; float16 becomes infinite beyond 65504), and then any of
//   +forward     only the forward pass is rounded
//   +random      gradients are rounded up or down at random
//   +ends        the first and the last layer stay in float32
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <positnn/positnn>
#include <positnn/rounded/layers.hpp>
#include "../nets/classify.hpp"
#include "../nets/conv.hpp"
#include "../nets/fc.hpp"
#include "../nets/resnet.hpp"
#include "halves.hpp"
#include "start_values.hpp"
#include "trainer.hpp"

namespace {
struct Floats { using Forward = float; using Backward = float; using Gradient = float; using Optimizer = float; using Loss = float; };

std::vector<std::string> split(const std::string& s, char at) {
	std::vector<std::string> parts(1);
	for (const char c : s) if (c == at) parts.emplace_back(); else parts.back() += c;
	return parts;
}
std::shared_ptr<rounded::Scheme> parse_scheme(const Options& o) {
	add_halves();
	auto scheme = std::make_shared<rounded::Scheme>();
	const std::vector<std::string> parts = split(o.type.substr(4), '+'), formats = split(parts[0], '-');
	if (formats.size() != 1 && formats.size() != 3) throw std::invalid_argument(o.type + ": one format, or three for weights, activations and gradients");
	scheme->weight = rounded::parse_format(formats[0]);
	scheme->activation = rounded::parse_format(formats[formats.size() == 3 ? 1 : 0]);
	scheme->gradient = rounded::parse_format(formats[formats.size() == 3 ? 2 : 0]);
	for (std::size_t i = 1; i < parts.size(); ++i) {
		if (parts[i] == "forward") scheme->forward_only = true;
		else if (parts[i] == "random") scheme->random_gradients = true;
		else if (parts[i] == "ends") scheme->exact_ends = true;
		else throw std::invalid_argument("There is no option +" + parts[i]);
	}
	scheme->seed = o.seed;
	return rounded::current_scheme() = scheme;
}

template<template<class> class Net, bool classifies>
class RoundedTrainer : public Trainer {
public:
	explicit RoundedTrainer(const Options& o) : scheme(parse_scheme(o)), scale(o.loss_scale), optimizer(begin(o), AdamOptions<float>(o.rate, 0.9, 0.999, 1e-8)) {
		const char* const n = std::getenv("POSIT_THREADS");
		set_parallel_threads(n ? std::size_t(std::max(std::atoi(n), 1)) : std::size_t(std::max(1u, std::thread::hardware_concurrency() / 2)));
	}
	double train(const Batch& b) override {
		net.train();
		const StdTensor<float> output = net.forward(images(b));
		StdTensor<float> delta(output.shape());
		const double loss = loss_of(output, b, &delta) / double(b.size());
		for (float& x : delta) x *= float(scale);
		optimizer.zero_grad();
		net.backward(delta);
		optimizer.step(scale);
		return loss;
	}
	Tested test(const Batch& b) override {
		net.eval();
		StdTensor<float> output = net.forward(images(b));
		Tested r;
		r.loss = loss_of(output, b, nullptr) * (classifies ? 1.0 : 784.0);
		if constexpr (classifies) {
			const auto found = output.template argmax<unsigned short>(1);
			for (std::size_t i = 0; i < b.size(); ++i) r.correct += found[i] == b.label[i];
		}
		r.output.assign(output.begin(), output.end());
		return r;
	}
	std::uint64_t digest() override {
		std::uint64_t h = 14695981039346656037ull;
		for (auto const& p : net.parameters()) for (const float x : p.weight) {
			h = (h ^ rounded::bits_of(x)) * 1099511628211ull;
			h ^= h >> 29;
		}
		return h;
	}
	void set_rate(double rate) override { optimizer.options().learning_rate = rate; }
	void report() const override {
		std::printf("bits per number, with scales: weights %.3f, activations %.3f, gradients %.3f\n", scheme->weights.bits_per_number(), scheme->activations.bits_per_number(), scheme->gradients.bits_per_number());
	}

private:
	auto& begin(const Options& o) {
		net.seed(o.seed);
		auto& parameters = net.parameters();
		std::vector<std::vector<std::size_t>> shapes;
		for (auto const& p : parameters) shapes.push_back(p.weight.shape());
		const auto values = start_values(shapes, o.seed, !std::is_same_v<Net<Floats>, Resnet<Floats>>);
		for (std::size_t n = 0; n < values.size(); ++n) std::copy(values[n].begin(), values[n].end(), parameters[n].weight.begin());
		return parameters;
	}
	static constexpr bool flat = std::is_same_v<Net<Floats>, Fc<Floats>>;
	static StdTensor<float> images(const Batch& b) {
		const std::size_t n = b.size();
		StdTensor<float> t = flat ? StdTensor<float>({ n, b.pixels() }) : StdTensor<float>({ n, b.channels, b.side, b.side });
		std::copy(b.input.begin(), b.input.end(), t.begin());
		return t;
	}
	// the sum over the images, and the gradient for each: cross entropy, or the mean square of the 784 errors, as in LibTorch
	static double loss_of(const StdTensor<float>& output, const Batch& b, StdTensor<float>* delta) {
		double sum = 0;
		const std::size_t n = b.size(), size = output.size() / n;
		for (std::size_t i = 0; i < n; ++i) {
			const float* const y = output.data() + i * size;
			if constexpr (classifies) {
				double most = y[0], all = 0;
				for (std::size_t k = 0; k < size; ++k) most = std::fmax(most, double(y[k]));
				for (std::size_t k = 0; k < size; ++k) all += std::exp(double(y[k]) - most);
				sum += std::log(all) + most - double(y[b.label[i]]);
				if (delta) for (std::size_t k = 0; k < size; ++k) (*delta)[i * size + k] = float(std::exp(double(y[k]) - most) / all - (k == b.label[i] ? 1.0 : 0.0));
			}
			else for (std::size_t k = 0; k < size; ++k) {
				const double e = double(y[k]) - double(b.wanted[i * size + k]);
				sum += e * e / double(size);
				if (delta) (*delta)[i * size + k] = float(2 * e / double(size));
			}
		}
		return sum;
	}

	std::shared_ptr<rounded::Scheme> scheme;             // before the network, whose layers take it
	double scale;
	Net<Floats> net;
	Adam<float> optimizer;
};
}

std::unique_ptr<Trainer> make_rounded(const Options& o) {
	if (o.net == "classify") return std::make_unique<RoundedTrainer<Classify, true>>(o);
	if (o.net == "fc") return std::make_unique<RoundedTrainer<Fc, false>>(o);
	if (o.net == "conv") return std::make_unique<RoundedTrainer<Conv, false>>(o);
	if (o.net == "resnet") return std::make_unique<RoundedTrainer<Resnet, true>>(o);
	return nullptr;
}
