#pragma once
// float_resnet.hpp: ResNet-20 of nets/resnet.hpp in LibTorch
#include <torch/torch.h>

namespace float_nets {
// ResNet-20 as in nets/resnet.hpp: the shortcut takes every second pixel and fills the new channels with zeros
struct BlockImpl : torch::nn::Module {
	BlockImpl(std::int64_t in, std::int64_t out, std::int64_t stride) : out(out), stride(stride), conv1(torch::nn::Conv2dOptions(in, out, 3).stride(stride).padding(1).bias(false)), bn1(out),
		conv2(torch::nn::Conv2dOptions(out, out, 3).padding(1).bias(false)), bn2(out) {
		register_module("conv1", conv1); register_module("bn1", bn1); register_module("conv2", conv2); register_module("bn2", bn2);
	}
	torch::Tensor forward(torch::Tensor x) {
		torch::Tensor y = bn2(conv2(torch::relu(bn1(conv1(x)))));
		torch::Tensor s = x;
		if (stride != 1 || x.size(1) != out) {
			s = x.index({ torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(torch::indexing::None, torch::indexing::None, stride), torch::indexing::Slice(torch::indexing::None, torch::indexing::None, stride) });
			s = torch::cat({ s, torch::zeros({ s.size(0), out - s.size(1), s.size(2), s.size(3) }, s.options()) }, 1);
		}
		return torch::relu(y + s);
	}
	std::int64_t out, stride;
	torch::nn::Conv2d conv1;
	torch::nn::BatchNorm2d bn1;
	torch::nn::Conv2d conv2;
	torch::nn::BatchNorm2d bn2;
};
TORCH_MODULE(Block);
struct ResnetImpl : torch::nn::Module {
	ResnetImpl() : conv(torch::nn::Conv2dOptions(3, 16, 3).padding(1).bias(false)), bn(16), fc(64, 10) {
		register_module("conv", conv); register_module("bn", bn);
		std::int64_t in = 16;
		for (const std::int64_t out : { 16, 32, 64 }) for (int i = 0; i < 3; ++i) {
			blocks->push_back(Block(in, out, i == 0 && out != 16 ? 2 : 1));
			in = out;
		}
		register_module("blocks", blocks);
		register_module("fc", fc);
	}
	torch::Tensor forward(torch::Tensor x) {
		x = torch::relu(bn(conv(x)));
		for (auto& b : *blocks) x = b->as<BlockImpl>()->forward(x);
		return fc(x.mean({ 2, 3 }));
	}
	torch::nn::Conv2d conv;
	torch::nn::BatchNorm2d bn;
	torch::nn::ModuleList blocks;
	torch::nn::Linear fc;
};
} // namespace float_nets
