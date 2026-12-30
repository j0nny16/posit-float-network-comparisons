#pragma once
// start_values.hpp: the same random numbers for every number type, on every computer. The functions of the standard
// library may differ from one compiler to the next, so only its generator is used
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

class Random {
public:
	explicit Random(std::uint64_t seed) : g(seed) {}
	double uniform() { return double(g() >> 11) * 0x1p-53; }                 // in [0, 1)
	std::size_t below(std::size_t n) { return std::size_t(uniform() * double(n)); }
	double normal() {
		if (left) { left = false; return second; }
		const double r = std::sqrt(-2.0 * std::log(1.0 - uniform())), a = 6.283185307179586 * uniform();
		second = r * std::sin(a);
		left = true;
		return r * std::cos(a);
	}
private:
	std::mt19937_64 g;
	double second = 0;
	bool left = false;
};

// Weights and biases as LibTorch begins with them: uniform up to 1/sqrt(inputs of an output). The inputs come from the
// second dimension of the weight and its kernel, for transposed convolutions as well, as LibTorch does it too. After
// weight and bias may follow the two parameters of a batch normalization, which begin as 1 and 0. biased_convolutions
// false: a convolution has no bias, so the two vectors after its weight belong to a batch normalization
template<class Shapes>
std::vector<std::vector<float>> start_values(const Shapes& shapes, std::uint64_t seed, bool biased_convolutions = true) {
	Random random(seed);
	std::vector<std::vector<float>> all;
	double bound = 0;
	int vectors = 0;                                                         // since the last weight
	bool normalized = false;                                                 // the vectors after this weight are those of a batch normalization
	for (const auto& s : shapes) {
		std::size_t size = 1;
		for (const auto n : s) size *= std::size_t(n);
		if (s.size() > 1) normalized = !biased_convolutions && s.size() == 4;
		vectors = s.size() > 1 ? 0 : vectors + 1 + (normalized && vectors == 0);
		if (s.size() > 1) bound = 1.0 / std::sqrt(double(size / std::size_t(s[0])));
		std::vector<float> x(size);
		if (vectors >= 2) std::fill(x.begin(), x.end(), vectors == 2 ? 1.0f : 0.0f);
		else for (float& v : x) v = float((2.0 * random.uniform() - 1.0) * bound);
		all.push_back(std::move(x));
	}
	return all;
}
