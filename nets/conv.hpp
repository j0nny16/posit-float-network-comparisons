#pragma once
// The convolutional denoising autoencoder of the thesis: two convolutions with stride 2 and two transposed ones back
#include <positnn/positnn>

template<typename T>
class Conv : public Layer<typename T::Optimizer> {
public:
	using O = typename T::Optimizer;
	using F = typename T::Forward;
	using B = typename T::Backward;
	using G = typename T::Gradient;

	Conv() : conv1(1, 16, 3, 2, 1), conv2(16, 32, 3, 2, 1), t_conv1(32, 16, 3, 2, 1, 1, 1), t_conv2(16, 1, 3, 2, 1, 1, 1) {
		this->register_module(conv1);   this->register_module(conv2);
		this->register_module(t_conv1); this->register_module(t_conv2);
	}
	void seed(unsigned) {}

	StdTensor<F> forward(StdTensor<F> x) {
		x = relu1.forward(conv1.forward(x));
		x = relu2.forward(conv2.forward(x));
		x = relu3.forward(t_conv1.forward(x));
		return sigmoid.forward(t_conv2.forward(x));
	}
	StdTensor<B> backward(StdTensor<B> x) {
		x = t_conv2.backward(sigmoid.backward(x));
		x = t_conv1.backward(relu3.backward(x));
		x = conv2.backward(relu2.backward(x));
		return conv1.backward(relu1.backward(x));
	}

private:
	Conv2d<O, F, B, G> conv1, conv2;
	ReLU relu1, relu2, relu3;
	TransposedConv2d<O, F, B, G> t_conv1, t_conv2;
	Sigmoid<O, O> sigmoid;          // more accurate at the output, as in the thesis
};
