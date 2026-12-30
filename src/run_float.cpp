// run_float.cpp: the same networks with LibTorch, in float32, bfloat16 or float16, for comparison
#include <torch/torch.h>
#include "float_resnet.hpp"
#include "start_values.hpp"
#include "trainer.hpp"

namespace {
namespace nn = torch::nn;
using torch::Tensor;

struct ClassifyImpl : nn::Module {
	ClassifyImpl() : conv1(nn::Conv2dOptions(1, 32, 3).padding(1)), conv2(nn::Conv2dOptions(32, 64, 3).padding(1)), fc1(3136, 128), fc2(128, 10), drop(0.25) {
		register_module("conv1", conv1); register_module("conv2", conv2); register_module("fc1", fc1); register_module("fc2", fc2); register_module("drop", drop);
	}
	Tensor forward(Tensor x) {
		x = torch::max_pool2d(torch::relu(conv1(x)), 2, 2);
		x = torch::max_pool2d(torch::relu(conv2(x)), 2, 2);
		return fc2(drop(torch::relu(fc1(x.flatten(1)))));
	}
	nn::Conv2d conv1, conv2;
	nn::Linear fc1, fc2;
	nn::Dropout drop;
};
struct FcImpl : nn::Module {
	FcImpl() {
		const int size[] = { 784, 512, 256, 128, 256, 512, 784 };
		for (int i = 0; i < 6; ++i) layers->push_back(nn::Linear(size[i], size[i + 1]));
		register_module("layers", layers);
	}
	Tensor forward(Tensor x) {
		x = x.flatten(1);
		for (std::size_t i = 0; i < 5; ++i) x = torch::relu(layers[i]->as<nn::Linear>()->forward(x));
		return torch::sigmoid(layers[5]->as<nn::Linear>()->forward(x));
	}
	nn::ModuleList layers;
};
struct ConvImpl : nn::Module {
	ConvImpl() : conv1(nn::Conv2dOptions(1, 16, 3).stride(2).padding(1)), conv2(nn::Conv2dOptions(16, 32, 3).stride(2).padding(1)),
		t_conv1(nn::ConvTranspose2dOptions(32, 16, 3).stride(2).padding(1).output_padding(1)), t_conv2(nn::ConvTranspose2dOptions(16, 1, 3).stride(2).padding(1).output_padding(1)) {
		register_module("conv1", conv1); register_module("conv2", conv2); register_module("t_conv1", t_conv1); register_module("t_conv2", t_conv2);
	}
	Tensor forward(Tensor x) { return torch::sigmoid(t_conv2(torch::relu(t_conv1(torch::relu(conv2(torch::relu(conv1(x)))))))); }
	nn::Conv2d conv1, conv2;
	nn::ConvTranspose2d t_conv1, t_conv2;
};
using float_nets::ResnetImpl;

template<class Net, bool classifies>
class FloatTrainer : public Trainer {
public:
	explicit FloatTrainer(const Options& o)
		: kind(o.type == "float32" ? torch::kFloat32 : o.type == "bfloat16" ? torch::kBFloat16 : torch::kFloat16), device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU), net(begin(o)),
		  optimizer(net->parameters(), torch::optim::AdamOptions(o.rate).eps(1e-8)) {}

	double train(const Batch& b) override {
		net->train();
		const Tensor output = net->forward(images(b.input, b));
		const Tensor loss = loss_of(output, b, torch::kMean);
		optimizer.zero_grad();
		loss.backward();
		optimizer.step();
		return loss.to(torch::kFloat32).template item<float>();
	}
	Tested test(const Batch& b) override {
		const torch::NoGradGuard none;
		net->eval();
		const Tensor output = net->forward(images(b.input, b));
		Tested r;
		r.loss = loss_of(output, b, torch::kSum).to(torch::kFloat32).template item<float>();
		if constexpr (classifies) r.correct = std::size_t(output.argmax(1).eq(labels(b)).sum().template item<std::int64_t>());
		const Tensor x = output.to(torch::kCPU, torch::kFloat32).contiguous();
		r.output.assign(x.template data_ptr<float>(), x.template data_ptr<float>() + x.numel());
		return r;
	}
	void set_rate(double rate) override {
		for (auto& group : optimizer.param_groups()) static_cast<torch::optim::AdamOptions&>(group.options()).lr(rate);
	}
	std::uint64_t digest() override {
		std::uint64_t h = 14695981039346656037ull;
		for (const Tensor& p : net->parameters()) {
			const Tensor x = p.detach().to(torch::kCPU, torch::kFloat32).contiguous();
			for (std::int64_t i = 0; i < x.numel(); ++i) {
				std::uint32_t bits;
				std::memcpy(&bits, x.template data_ptr<float>() + i, sizeof bits);
				h = (h ^ bits) * 1099511628211ull;
				h ^= h >> 29;
			}
		}
		return h;
	}

private:
	nn::ModuleHolder<Net> begin(const Options& o) {
		torch::manual_seed(o.seed);
		nn::ModuleHolder<Net> n(std::make_shared<Net>());
		const torch::NoGradGuard none;
		std::vector<std::vector<std::int64_t>> shapes;
		for (const Tensor& p : n->parameters()) shapes.push_back(p.sizes().vec());
		const auto values = start_values(shapes, o.seed, !std::is_same_v<Net, ResnetImpl>);
		std::size_t i = 0;
		for (Tensor& p : n->parameters()) { p.copy_(torch::tensor(values[i]).reshape(p.sizes())); ++i; }
		n->to(device, kind);
		return n;
	}
	Tensor images(const std::vector<float>& x, const Batch& b) const { return torch::tensor(x).reshape({ -1, std::int64_t(b.channels), std::int64_t(b.side), std::int64_t(b.side) }).to(device, kind); }
	Tensor labels(const Batch& b) const { return torch::tensor(std::vector<std::int64_t>(b.label.begin(), b.label.end())).to(device); }
	template<class Reduction> Tensor loss_of(const Tensor& output, const Batch& b, Reduction reduction) const {
		namespace f = torch::nn::functional;
		if constexpr (classifies) return f::cross_entropy(output.to(torch::kFloat32), labels(b), f::CrossEntropyFuncOptions().reduction(reduction));
		else return f::mse_loss(output, images(b.wanted, b).reshape_as(output), f::MSELossFuncOptions().reduction(reduction));
	}
	torch::Dtype kind;
	torch::Device device;
	nn::ModuleHolder<Net> net;
	torch::optim::Adam optimizer;
};
}

std::unique_ptr<Trainer> make_float(const Options& o) {
	if (o.net == "classify") return std::make_unique<FloatTrainer<ClassifyImpl, true>>(o);
	if (o.net == "fc") return std::make_unique<FloatTrainer<FcImpl, false>>(o);
	if (o.net == "conv") return std::make_unique<FloatTrainer<ConvImpl, false>>(o);
	if (o.net == "resnet") return std::make_unique<FloatTrainer<ResnetImpl, true>>(o);
	return nullptr;
}
