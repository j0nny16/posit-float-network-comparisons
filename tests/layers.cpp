// layers.cpp: random layers on the graphics card, bit by bit against the processor
//   test-layers [cases] [seed] [shapes ...]        shapes of the kernels, such as 32x16x8x2: then with three formats, and
//                                                  some layers as large as those of a network
#include <cstdio>
#include <cstring>
#include "probe.hpp"
#include "device/start.hpp"
#include "src/start_values.hpp"

template<class P> unsigned long long code(const P& x) { unsigned long long c = 0; std::memcpy(&c, static_cast<const void*>(&x), sizeof x); return c; }

template<unsigned nbits, unsigned es>
int check(const cl::Device& d, const posit_cl::Settings& set, int cases, std::uint64_t seed, bool large_ones = false) {
	using P = sw::universal::posit<nbits, es>;
	device::Layers<nbits, es> card(d, set, device::Use::always);
	Random r(seed);
	const auto pick = [&](std::size_t from, std::size_t to) { return from + r.below(to - from + 1); };
	int wrong = 0, kinds[4] = {};
	for (int n = 0; n < cases; ++n) {
		// ordinary numbers, sparse ones, any encodings, and now and then a NaR
		const std::size_t values = pick(0, 9);
		const auto fill = [&](std::size_t size) {
			std::vector<P> x(size);
			for (P& v : x) {
				if (values == 9) v.setbits(std::uint64_t(r.uniform() * double(1ull << nbits)));
				else v = values > 5 && r.uniform() < 0.7 ? P(0) : P(r.normal() * std::ldexp(1.0, int(values) - 4));
				if (v.isnar()) v = P(1);
			}
			if (values == 3 && n % 5 == 0) x[r.below(size)].setnar();
			return x;
		};
		const int kind = n % 4;
		card.finer = n / 4 % 2;                                // a network gets there when a layer is called again
		std::vector<P> expected, found;
		std::string shape;
		if (kind == 0) {
			const std::size_t rows = pick(1, 150), columns = pick(1, 150), K = pick(1, n % 3 ? 100 : 1500);
			const bool a_turned = r.below(2), b_turned = r.below(2), extra = r.below(2);
			const auto a = fill(rows * K), b = fill(columns * K), c = fill(columns);
			expected.resize(rows * columns);
			found = expected;
			const auto run = [&](auto&& f, P* to) { f(rows, columns, K, a.data(), a_turned ? 1 : K, a_turned ? rows : 1, b.data(), b_turned ? 1 : K, b_turned ? columns : 1, extra ? c.data() : nullptr, to); };
			run([](auto... x) { vectorized::processor::matmul<nbits, es>(x...); }, expected.data());
			run([&](auto... x) { card.matmul(x...); }, found.data());
			shape = posit_cl::format_text("matmul %zu x %zu x %zu %d%d%d", rows, columns, K, a_turned, b_turned, extra);
		}
		else {
			vectorized::Convolution C{};
			const bool as_in_a_network = large_ones && n % 5 == 0;
			C.batch = pick(1, 9); C.in_channels = pick(1, 12); C.out_channels = pick(1, 20);
			C.kernel_h = pick(1, 5); C.kernel_w = pick(1, 5); C.stride = pick(1, 3); C.dilation = pick(1, 3); C.padding = pick(0, 2);
			if (as_in_a_network) { C.batch = pick(16, 128); C.in_channels = pick(8, 32); C.out_channels = pick(8, 64); }
			const std::size_t high = (C.kernel_h - 1) * C.dilation + 1, wide = (C.kernel_w - 1) * C.dilation + 1;
			const auto large = [&](std::size_t window) { return std::max<std::size_t>(window, 2 * C.padding + 1) + pick(0, 14); };
			C.in_h = large(high); C.in_w = large(wide);
			C.out_h = (C.in_h + 2 * C.padding - high) / C.stride + 1; C.out_w = (C.in_w + 2 * C.padding - wide) / C.stride + 1;
			const std::size_t in = C.batch * C.in_channels * C.in_h * C.in_w, w = C.in_channels * C.out_channels * C.kernel_h * C.kernel_w;
			if (kind == 3) {
				const auto x = fill(in), e = fill(C.batch * C.out_channels * C.out_h * C.out_w);
				expected.resize(w);
				found = expected;
				vectorized::processor::convolution_gradient<nbits, es>(C, x.data(), e.data(), expected.data());
				card.convolution_gradient(C, x.data(), e.data(), found.data());
			}
			else {
				if (kind == 2) {                       // from the smaller image to the larger one, with up to stride - 1 more rows
					std::swap(C.in_h, C.out_h); std::swap(C.in_w, C.out_w);
				}
				const auto x = fill(C.batch * C.in_channels * C.in_h * C.in_w), weight = fill(w), bias = fill(C.out_channels);
				P const* const b = r.below(2) ? bias.data() : nullptr;
				expected.resize(C.batch * C.out_channels * C.out_h * C.out_w);
				found = expected;
				if (kind == 1) { vectorized::processor::convolution<nbits, es>(C, x.data(), weight.data(), b, expected.data()); card.convolution(C, x.data(), weight.data(), b, found.data()); }
				else { vectorized::processor::transposed_convolution<nbits, es>(C, x.data(), weight.data(), b, expected.data()); card.transposed_convolution(C, x.data(), weight.data(), b, found.data()); }
			}
			shape = posit_cl::format_text("%s batch %zu, %zux%zux%zu to %zux%zux%zu, kernel %zux%zu, stride %zu, padding %zu, dilation %zu", kind == 1 ? "convolution" : kind == 2 ? "transposed" : "gradient", C.batch, C.in_channels, C.in_h, C.in_w,
				C.out_channels, C.out_h, C.out_w, C.kernel_h, C.kernel_w, C.stride, C.padding, C.dilation);
		}
		++kinds[kind];
		std::vector<std::size_t> bad;
		for (std::size_t i = 0; i < expected.size(); ++i) if (std::memcmp(&expected[i], &found[i], sizeof(P)) != 0) bad.push_back(i);
		if (!bad.empty() && ++wrong <= 5) {
			std::printf("posit<%u,%u> %s, values %zu: %zu of %zu differ, from %zu to %zu:", nbits, es, shape.c_str(), values, bad.size(), expected.size(), bad.front(), bad.back());
			for (std::size_t i = 0; i < bad.size() && i < 6; ++i) std::printf(" [%zu] %llx not %llx", bad[i], code(found[bad[i]]), code(expected[bad[i]]));
			std::printf("\n");
		}
	}
	if (!card.working()) { std::printf("posit<%u,%u>: the card gave up\n", nbits, es); return 1; }
	std::printf("posit<%u,%u>: %d products, %d convolutions, %d transposed ones, %d gradients, %d wrong; %zu ran on the card\n", nbits, es, kinds[0], kinds[1], kinds[2], kinds[3], wrong, card.on_card());
	std::fflush(stdout);
	return wrong != 0;
}

int main(int argc, char** argv) {
	const int cases = argc > 1 ? std::atoi(argv[1]) : 200;
	const std::uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;
	int failed = 0;
	const auto all = device::cards(argc > 3);            // with shapes given it looks for the cause of errors
	if (all.empty()) { std::printf("no graphics card\n"); return 77; }
	for (const cl::Candidate& c : all) {
		std::printf("%s\n", c.name.c_str());
		cl::Device& d = *new cl::Device(c);
		posit_cl::Report quiet("", true);
		posit_cl::Settings set;
		set.dot = posit_cl::probe_dots(d, quiet, -1);
		set.memory = std::min<std::size_t>(std::size_t(256) << 20, d.info<cl_ulong>(CL_DEVICE_MAX_MEM_ALLOC_SIZE));
		// with panels of 16 rows and of 8: how the last one is filled depends on that
		std::vector<const char*> shapes(argv + std::min(argc, 3), argv + argc);
		if (shapes.empty()) shapes = { "32x16x4x2", "64x8x4x2" };
		for (const char* const shape : shapes) {
			if (!posit_cl::parse(shape, set.planes)) { std::printf("%s is not a shape\n", shape); return 2; }
			posit_cl::parse(shape, set.one_plane);
			std::printf("with the shape %s\n", shape);
			if (argc > 3) {
				try { failed += check<8, 2>(d, set, cases, seed, true) + check<16, 2>(d, set, cases, seed, true) + check<32, 2>(d, set, cases, seed, true); }
				catch (const cl::Error& e) { std::printf("%s\n", e.what()); ++failed; }
				continue;
			}
#ifndef THREE_FORMATS                                  // builds in a fraction of the time, but only for shapes that are given
			failed += check<8, 0>(d, set, cases, seed) + check<8, 1>(d, set, cases, seed) + check<8, 2>(d, set, cases, seed) + check<8, 3>(d, set, cases, seed) + check<8, 4>(d, set, cases, seed);
			failed += check<16, 1>(d, set, cases, seed) + check<16, 2>(d, set, cases, seed) + check<16, 3>(d, set, cases, seed) + check<16, 4>(d, set, cases, seed) + check<32, 2>(d, set, cases, seed);
#endif
		}
	}
	std::printf(failed ? "FAILED\n" : "ALL OK\n");
	std::fflush(stdout);
	std::_Exit(failed != 0);
}
