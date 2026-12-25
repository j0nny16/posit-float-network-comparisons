#pragma once
// The DCGAN of the notebook GAN_using_MNIST_dataset.ipynb: a generator that makes images of 28 x 28 pixels from 100
// random numbers, and a discriminator that tells them from real ones. The notebook has 256 and 128 channels
#include <positnn/positnn>

// tanh with the nearest posit for every result. The layer Tanh of PositNN computes (1 - e^-2x) / (1 + e^-2x) instead,
// whose subtraction loses small x: with posit<8,2> everything up to 1/64 becomes 0
template<typename F>
class NearestTanh {
public:
	StdTensor<F> forward(StdTensor<F> const& x) {
		output = StdTensor<F>(x.shape());
		parallel_blocks(x.size(), 512, 64, [&](size_t const begin, size_t const end) { for(size_t i=begin; i<end; i++) output[i] = sw::universal::tanh(x[i]); });
		return output;
	}
	StdTensor<F> backward(StdTensor<F> const& delta) const {
		StdTensor<F> d(delta.shape());
		parallel_blocks(d.size(), 2048, 64, [&](size_t const begin, size_t const end) { for(size_t i=begin; i<end; i++) d[i] = fma(output[i], -output[i], F(1))*delta[i]; });
		return d;
	}
private:
	StdTensor<F> output;
};

template<typename T>
class Generator : public Layer<typename T::Optimizer> {
public:
	using O = typename T::Optimizer;
	using F = typename T::Forward;
	using B = typename T::Backward;
	using G = typename T::Gradient;

	Generator(size_t const channels, bool const _nearest) :
		conv1(100, channels, 7, 1, 0), conv2(channels, channels/2, 4, 2, 1), conv3(channels/2, 1, 4, 2, 1), norm1(channels), norm2(channels/2), nearest(_nearest) {
		this->register_module(conv1); this->register_module(norm1);
		this->register_module(conv2); this->register_module(norm2);
		this->register_module(conv3);
	}
	StdTensor<F> forward(StdTensor<F> x) {
		x = relu1.forward(norm1.forward(conv1.forward(x)));
		x = relu2.forward(norm2.forward(conv2.forward(x)));
		x = conv3.forward(x);
		return nearest ? nearest_tanh.forward(x) : tanh.forward(x);
	}
	StdTensor<B> backward(StdTensor<B> x) {
		x = conv3.backward(nearest ? nearest_tanh.backward(x) : tanh.backward(x));
		x = conv2.backward(norm2.backward(relu2.backward(x)));
		return conv1.backward(norm1.backward(relu1.backward(x)));
	}

private:
	TransposedConv2d<O, F, B, G> conv1, conv2, conv3;
	BatchNorm2d<O, F, B, G> norm1, norm2;
	ReLU relu1, relu2;
	Tanh<F, B> tanh;
	NearestTanh<F> nearest_tanh;
	bool nearest;
};

// Returns the values before the sigmoid, which belongs to the loss here: see src/gan_posit.cpp
template<typename T>
class Discriminator : public Layer<typename T::Optimizer> {
public:
	using O = typename T::Optimizer;
	using F = typename T::Forward;
	using B = typename T::Backward;
	using G = typename T::Gradient;

	explicit Discriminator(size_t const channels) : conv1(1, channels, 4, 2, 1), conv2(channels, 2*channels, 4, 2, 1), conv3(2*channels, 1, 7, 1, 0), norm(2*channels) {
		this->register_module(conv1);
		this->register_module(conv2); this->register_module(norm);
		this->register_module(conv3);
	}
	StdTensor<F> forward(StdTensor<F> x) {
		x = relu1.forward(conv1.forward(x));
		x = relu2.forward(norm.forward(conv2.forward(x)));
		return conv3.forward(x);
	}
	StdTensor<B> backward(StdTensor<B> x) {
		x = conv3.backward(x);
		x = conv2.backward(norm.backward(relu2.backward(x)));
		return conv1.backward(relu1.backward(x));
	}

private:
	Conv2d<O, F, B, G> conv1, conv2, conv3;
	BatchNorm2d<O, F, B, G> norm;
	LeakyReLU relu1{0.2f}, relu2{0.2f};
};
