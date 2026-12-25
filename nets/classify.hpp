#pragma once
// The classifier of the thesis: two convolutions with ReLU and pooling, then two linear layers with dropout
#include <positnn/positnn>

template<typename T>
class Classify : public Layer<typename T::Optimizer> {
public:
	using O = typename T::Optimizer;
	using F = typename T::Forward;
	using B = typename T::Backward;
	using G = typename T::Gradient;

	Classify() : conv1(1, 32, 3, 1, 1), conv2(32, 64, 3, 1, 1), fc1(3136, 128), fc2(128, 10), pool1(2), pool2(2), drop(0.25f) {
		this->register_module(conv1); this->register_module(conv2);
		this->register_module(fc1);   this->register_module(fc2);
		this->register_module(drop);
	}
	void seed(unsigned const s) { drop.seed(s); }

	StdTensor<F> forward(StdTensor<F> x) {
		images = x.shape()[0];
		x = pool1.forward(relu1.forward(conv1.forward(x)));
		x = pool2.forward(relu2.forward(conv2.forward(x)));
		x.reshape({images, 3136});
		x = relu3.forward(fc1.forward(x));
		x = drop.forward(x);
		return fc2.forward(x);
	}
	StdTensor<B> backward(StdTensor<B> x) {
		x = fc2.backward(x);
		x = drop.backward(x);
		x = relu3.backward(x);
		x = fc1.backward(x);
		x.reshape({images, 64, 7, 7});
		x = pool2.backward(x);
		x = relu2.backward(x);
		x = conv2.backward(x);
		x = pool1.backward(x);
		x = relu1.backward(x);
		return conv1.backward(x);
	}

private:
	Conv2d<O, F, B, G> conv1, conv2;
	Linear<O, F, B, G> fc1, fc2;
	MaxPool2d<F, B> pool1, pool2;
	ReLU relu1, relu2, relu3;
	Dropout<O> drop;
	size_t images = 0;
};
