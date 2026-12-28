#pragma once
// types.hpp: which posits a network computes with. As in the thesis: es is the same everywhere, and a network with
// 8 bits keeps the optimizer and the loss in 16. Only the GAN may have another es there
#include <algorithm>
#include <universal/number/posit/posit.hpp>

template<unsigned nbits, unsigned es, unsigned optimizer_es = es>
struct Types {
	using Forward = sw::universal::posit<nbits, es>;
	using Backward = Forward;
	using Gradient = Forward;
	using Optimizer = sw::universal::posit<(nbits < 16 ? 16 : nbits), optimizer_es>;
	using Loss = Optimizer;
};

// A format for every role: weights and activations, the way back, the gradients of the weights, and the optimizer with its own
// weights and the loss. Without the last one these have at least 16 bits and the es of the first. With three equal formats these
// are the types above
template<unsigned bits, unsigned es, unsigned backward_bits, unsigned backward_es, unsigned gradient_bits, unsigned gradient_es,
	unsigned optimizer_bits = std::max({ 16u, bits, backward_bits, gradient_bits }), unsigned optimizer_es = es>
struct RoleTypes {
	using Forward = sw::universal::posit<bits, es>;
	using Backward = sw::universal::posit<backward_bits, backward_es>;
	using Gradient = sw::universal::posit<gradient_bits, gradient_es>;
	using Optimizer = sw::universal::posit<optimizer_bits, optimizer_es>;
	using Loss = Optimizer;
};
