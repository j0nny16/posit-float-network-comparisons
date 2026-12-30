#pragma once
// posit_trainer.hpp: a network of nets/ with PositNN
#include <cstring>
#include <type_traits>
#include <universal/number/posit/posit.hpp>
#include <positnn/positnn>
#include "../nets/fc.hpp"
#include "../nets/resnet.hpp"
#include "start_values.hpp"
#include "trainer.hpp"
#include "types.hpp"

template<template<class> class Net, class T, bool classifies>
class PositTrainer : public Trainer {
public:
	using F = typename T::Forward;
	using B = typename T::Backward;
	using O = typename T::Optimizer;
	using L = typename T::Loss;
	using Label = unsigned short;

	explicit PositTrainer(const Options& o) : loss_scale(o.loss_scale), tensor_scale(o.tensor_scale), scaler(o.dynamic_loss_scale ? std::make_unique<CenteredLossScaler<B>>() : nullptr), optimizer(begin(o), AdamOptions<O>(double(float(o.rate)), 0.9, 0.999, 1e-8)) {}

	double train(const Batch& b) override {
		net.train();
		const StdTensor<F> output = net.forward(images(b));
		const auto step = [&](auto&& loss) {
			optimizer.zero_grad();
			if (scaler) {
				scaler->backward(loss, net);
				optimizer.step(scaler->scale());
				scaler->update();
				return double(loss.template item<float>());
			}
			// With scales the loss gives its derivative in the type of the optimizer, and it is rounded once its scale is known
			if (tensor_scale) loss.template backward_scaled<B>(net, loss_scale);
			else loss.backward(net, loss_scale);
			optimizer.step(loss_scale);
			return double(loss.template item<float>());
		};
		if (tensor_scale || scaler) {
			const StdTensor<O> plain = scale::plain<O>(output);
			if constexpr (classifies) return step(cross_entropy_loss<O, O, Label, L>(plain, labels(b), Reduction::Mean));
			else return step(mse_loss<O, O, L>(plain, like(b.wanted, plain), Reduction::Mean));
		}
		if constexpr (classifies) return step(cross_entropy_loss<F, B, Label, L>(output, labels(b), Reduction::Mean));
		else return step(mse_loss<F, B, L>(output, like(b.wanted, output), Reduction::Mean));
	}

	Tested test(const Batch& b) override {
		net.eval();
		const StdTensor<F> out = net.forward(images(b));
		return tensor_scale ? tested(scale::plain<O>(out), b) : tested(out, b);
	}

	template<class V> Tested tested(StdTensor<V> output, const Batch& b) {
		Tested r;
		if constexpr (classifies) {
			const StdTensor<Label> wanted = labels(b);
			r.loss = double(cross_entropy_loss<V, V, Label, L>(output, wanted, Reduction::Sum).template item<float>());
			const auto found = output.template argmax<Label>(1);
			for (std::size_t i = 0; i < b.size(); ++i) r.correct += found[i] == wanted[i];
		}
		else r.loss = double(mse_loss<V, V, L>(output, like(b.wanted, output), Reduction::Sum).template item<float>());
		r.output.resize(output.size());
		for (std::size_t i = 0; i < output.size(); ++i) r.output[i] = float(output[i]);
		return r;
	}

	std::uint64_t digest() override {
		std::uint64_t h = 14695981039346656037ull;
		for (auto const& p : net.parameters()) for (std::size_t i = 0; i < p.weight.size(); ++i) {
			const double x = p.weight[i].isnar() ? 1e300 : double(p.weight[i]);
			std::uint64_t bits;
			std::memcpy(&bits, &x, sizeof bits);
			h = (h ^ bits) * 1099511628211ull;
			h ^= h >> 29;
		}
		return h;
	}

	std::string note() const override { return scaler ? "  loss scale 2^" + std::to_string(scaler->exponent()) : ""; }
	void set_rate(double rate) override { optimizer.options().learning_rate = rate; }


private:
	auto& begin(const Options& o) {
		net.seed(o.seed);
		auto& parameters = net.parameters();
		std::vector<std::vector<std::size_t>> shapes;
		for (auto const& p : parameters) shapes.push_back(p.weight.shape());
		const auto values = start_values(shapes, o.seed, !std::is_same_v<Net<T>, Resnet<T>>);
		std::size_t n = 0;
		for (auto& p : parameters) {
			for (std::size_t i = 0; i < p.weight.size(); ++i) p.weight[i] = O(values[n][i]);
			p.update();
			++n;
		}
		if (o.tensor_scale) net.scale_tensors();
		return parameters;
	}
	template<class V> static void convert(const std::vector<float>& from, StdTensor<V>& to) {
		parallel_blocks(from.size(), 4096, 64, [&](std::size_t first, std::size_t end) { for (std::size_t i = first; i < end; ++i) to[i] = V(from[i]); });
	}
	static constexpr bool flat = std::is_same_v<Net<T>, Fc<T>>;
	static StdTensor<F> images(const Batch& b) {
		const std::size_t n = b.size();
		StdTensor<F> t = flat ? StdTensor<F>({ n, b.pixels() }) : StdTensor<F>({ n, b.channels, b.side, b.side });
		convert(b.input, t);
		return t;
	}
	template<class V> static StdTensor<V> like(const std::vector<float>& x, const StdTensor<V>& other) {
		StdTensor<V> t(other.shape());
		convert(x, t);
		return t;
	}
	static StdTensor<Label> labels(const Batch& b) {
		StdTensor<Label> t({ b.size() });
		for (std::size_t i = 0; i < b.size(); ++i) t[i] = b.label[i];
		return t;
	}

	double loss_scale;
	bool tensor_scale;
	std::unique_ptr<LossScaler<B>> scaler;               // dynamic loss scaling, or none
	Net<T> net;
	Adam<O> optimizer;
};
