#pragma once
// scales.hpp: the factors for the loss that the thesis found for posits of 8 bits, whose gradients would vanish without
// (sweep.sh there). The type "posit8_2_ls" uses them, "posit8_2" does not
#include <string>

inline double loss_scale_of(const std::string& net, const std::string& dataset, unsigned es) {
	struct Entry { const char* net; const char* dataset; unsigned es; double scale; };
	static const Entry all[] = {
		{ "conv", "MNIST", 1, 8 },           { "fc", "MNIST", 1, 1 },                { "classify", "MNIST", 1, 65536 },
		{ "conv", "MNIST", 2, 65536 },       { "fc", "MNIST", 2, 33554432 },         { "classify", "MNIST", 2, 8192 },
		{ "conv", "MNIST", 3, 131072 },      { "fc", "MNIST", 3, 67108864 },         { "classify", "MNIST", 3, 524288 },
		{ "conv", "MNIST", 4, 8388608 },     { "fc", "MNIST", 4, 67108864 },         { "classify", "MNIST", 4, 131072 },
		{ "conv", "FashionMNIST", 1, 2048 }, { "fc", "FashionMNIST", 1, 16777216 },  { "classify", "FashionMNIST", 1, 8192 },
		{ "conv", "FashionMNIST", 2, 16384 },{ "fc", "FashionMNIST", 2, 33554432 },  { "classify", "FashionMNIST", 2, 16384 },
		{ "conv", "FashionMNIST", 3, 131072 },{ "fc", "FashionMNIST", 3, 67108864 }, { "classify", "FashionMNIST", 3, 32768 },
	};
	for (const Entry& e : all) if (net == e.net && dataset == e.dataset && es == e.es) return e.scale;
	return 0;
}
