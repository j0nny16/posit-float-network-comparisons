#pragma once
// The fully connected denoising autoencoder of the thesis: 784-512-256-128-256-512-784
#include <positnn/positnn>

template<typename T>
class Fc : public Layer<typename T::Optimizer> {
public:
	using O = typename T::Optimizer;
	using F = typename T::Forward;
	using B = typename T::Backward;
	using G = typename T::Gradient;

	Fc() : fc1(784, 512), fc2(512, 256), fc3(256, 128), fc4(128, 256), fc5(256, 512), fc6(512, 784) {
		for(auto* const layer : {&fc1, &fc2, &fc3, &fc4, &fc5, &fc6})
			this->register_module(*layer);
	}
	void seed(unsigned) {}

	StdTensor<F> forward(StdTensor<F> x) {
		x = relu1.forward(fc1.forward(x));
		x = relu2.forward(fc2.forward(x));
		x = relu3.forward(fc3.forward(x));
		x = relu4.forward(fc4.forward(x));
		x = relu5.forward(fc5.forward(x));
		return sigmoid.forward(fc6.forward(x));
	}
	StdTensor<B> backward(StdTensor<B> x) {
		x = fc6.backward(sigmoid.backward(x));
		x = fc5.backward(relu5.backward(x));
		x = fc4.backward(relu4.backward(x));
		x = fc3.backward(relu3.backward(x));
		x = fc2.backward(relu2.backward(x));
		return fc1.backward(relu1.backward(x));
	}

private:
	Linear<O, F, B, G> fc1, fc2, fc3, fc4, fc5, fc6;
	ReLU relu1, relu2, relu3, relu4, relu5;
	Sigmoid<O, O> sigmoid;          // more accurate at the output, as in the thesis
};
