#pragma once
// types.hpp: which posits a network computes with. As in the thesis: es is the same everywhere, and a network with
// 8 bits keeps the optimizer and the loss in 16. Only the GAN may have another es there
#include <universal/number/posit/posit.hpp>

template<unsigned nbits, unsigned es, unsigned optimizer_es = es>
struct Types {
	using Forward = sw::universal::posit<nbits, es>;
	using Backward = Forward;
	using Gradient = Forward;
	using Optimizer = sw::universal::posit<(nbits < 16 ? 16 : nbits), optimizer_es>;
	using Loss = Optimizer;
};
