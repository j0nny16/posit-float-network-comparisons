#pragma once
// network.hpp: a network of linear layers that computes a function of two coordinates, together with its first and second
// derivatives by them, and the gradients of a loss that depends on all of these.
//
// The derivatives go through the network next to the values, as more rows of the same matrices: a linear layer maps the
// derivative of its input to the one of its output with its weights and without its bias, and behind an activation f
//     y = f(z)    y_x = f'(z) z_x    y_xx = f'(z) z_xx + f''(z) z_x z_x
// So a residual of a differential equation costs three matrix products per layer and step, as any other loss does.
//
// The roles have formats of their own:
//     forward     weights, activations and derivatives on the way to the output
//     backward    derivatives of the loss on their way back, and the weights they are multiplied with
//     gradient    the products of both that give the gradients of the weights
//     optimizer   the weights that are kept, their gradients, the loss, and all vectors of the optimizer
// Values that change their role are rounded to its format. The gradients are divided by the number of points at the end, in
// the format of the optimizer.
#include <array>
#include <random>
#include <stdexcept>
#include "numbers.hpp"

struct Roles {
	const Numbers *forward, *backward, *gradient, *optimizer;
	// "a-b-c-d" in the order above. "a" stands for a-a-a-d, where d is what the format is usually trained with: itself,
	// but 16 bits for narrower posits, and float32 for narrower floats
	static Roles parse(const std::string& name) {
		std::vector<std::string> parts(1);
		for (const char c : name) if (c == '-') parts.emplace_back(); else parts.back() += c;
		if (parts.size() == 1) {
			const std::string a = parts[0];
			std::string d = a;
			unsigned bits = 0, es = 0;
			if (std::sscanf(a.c_str(), "posit%u_%u", &bits, &es) == 2) { if (bits < 16) d = "posit16_" + std::to_string(std::max(es, 1u)); }
			else if (!a.starts_with("float64") && !a.starts_with("float32")) d = "float32";
			parts = { a, a, a, d };
		}
		if (parts.size() != 4) throw std::invalid_argument(name + ": one format, or four for forward, backward, gradient and optimizer");
		return { &numbers(parts[0]), &numbers(parts[1]), &numbers(parts[2]), &numbers(parts[3]) };
	}
	std::string name() const { return forward->name + "-" + backward->name + "-" + gradient->name + "-" + optimizer->name; }
};

// The rows of a matrix of inputs: points, and behind them for the first `inner` of these the derivatives by both coordinates up to `order`
struct Rows {
	std::size_t points = 0, inner = 0;
	std::array<int, 2> order = { 0, 0 };
	std::size_t count() const { return points + inner * std::size_t(order[0] + order[1]); }
	std::size_t first(int coordinate, int derivative) const { return points + inner * std::size_t((coordinate ? order[0] : 0) + derivative - 1); }
};

struct Shape {
	Activation activation = Activation::tanh;
	std::size_t inputs = 2, width = 32, hidden = 3;                     // hidden: layers with an activation behind them
	double first_omega = 1, omega = 1;                                  // of the sine
};

class Network {
public:
	Network(const Roles& r, const Shape& s) : roles(r), shape(s) {
		std::size_t in = s.inputs, at = 0;
		for (std::size_t l = 0; l <= s.hidden; ++l) {
			const std::size_t out = l < s.hidden ? s.width : 1;
			layers.push_back({ in, out, at, at + in * out });
			at += (in + 1) * out;
			in = out;
		}
		size_ = at;
		states.resize(layers.size());
	}
	std::size_t size() const { return size_; }

	// The start of a sine network is that of Sitzmann et al. 2020, that of a tanh network the one of Glorot and Bengio
	std::vector<double> start(unsigned seed) const {
		std::mt19937_64 random(seed);
		const auto number = [&](double bound) { return bound * (2 * (double(random() >> 11) * 0x1p-53) - 1); };
		std::vector<double> w(size_);
		for (std::size_t l = 0; l < layers.size(); ++l) {
			const Layer& a = layers[l];
			const bool sine = shape.activation == Activation::sine;
			const double bound = !sine ? std::sqrt(6.0 / double(a.in + a.out)) : l == 0 ? 1.0 / double(a.in) : std::sqrt(6.0 / double(a.in)) / shape.omega;
			for (std::size_t i = 0; i < a.in * a.out; ++i) w[a.weight + i] = number(bound);
			if (sine) for (std::size_t i = 0; i < a.out; ++i) w[a.bias + i] = number(1 / std::sqrt(double(a.in)));
		}
		return w;
	}

	// input: [rows][inputs] in the format of the forward role. The result stays valid until the next call
	const Array& forward(const Rows& rows, const Array& input, const Array& weight, bool keep = true) {
		const Numbers& F = *roles.forward;
		const Array& w = as(weight, F, forward_weight);
		const std::size_t n = rows.count(), derived = n - rows.points;
		if (keep) shown = rows;
		const Array* x = &input;
		for (std::size_t l = 0; l < layers.size(); ++l) {
			const Layer& a = layers[l];
			State& s = states[l];
			s.input = x;
			s.z.resize(F, n * a.out);
			F.product({ rows.points, a.out, a.in, a.in, 1, a.in, 1 }, x->at(), w.at(a.weight), w.at(a.bias), s.z.at());
			if (derived) F.product({ derived, a.out, a.in, a.in, 1, a.in, 1 }, x->at(rows.points * a.in), w.at(a.weight), nullptr, s.z.at(rows.points * a.out));
			if (l + 1 == layers.size()) return s.z;
			const std::size_t m = rows.points * a.out, inner = rows.inner * a.out;
			s.y.resize(F, n * a.out);
			s.first.resize(F, m);
			if (derived) { s.second.resize(F, m); s.third.resize(F, m); }
			F.activate(shape.activation, l == 0 ? shape.first_omega : shape.omega, m, s.z.at(), s.y.at(), s.first.at(), derived ? s.second.at() : nullptr, derived ? s.third.at() : nullptr);
			for (int c = 0; c < 2; ++c) if (rows.order[std::size_t(c)]) {
				const std::size_t one = rows.first(c, 1) * a.out, two = one + inner;
				const bool both = rows.order[std::size_t(c)] == 2;
				F.derive(inner, s.first.at(), s.second.at(), s.z.at(one), both ? s.z.at(two) : nullptr, s.y.at(one), both ? s.y.at(two) : nullptr);
			}
			x = &s.y;
		}
		return *x;
	}

	// After forward(). delta: the derivatives of the loss by every row of the output, before a division by `by`
	void backward(const Array& delta, const Array& weight, double by, Array& gradient) {
		const Numbers &B = *roles.backward, &G = *roles.gradient, &O = *roles.optimizer;
		const Array& w = as(weight, B, backward_weight);
		const Rows& rows = shown;
		const std::size_t n = rows.count();
		gradient.resize(O, size_);
		Array d = as(delta, B, space), sums(G, size_);
		for (std::size_t l = layers.size(); l-- > 0;) {
			const Layer& a = layers[l];
			const Array &dg = as(d, G, delta_space), &xg = as(*states[l].input, G, input_space);
			G.product({ a.out, a.in, n, 1, a.out, 1, a.in }, dg.at(), xg.at(), nullptr, sums.at(a.weight));
			G.column_sums(rows.points, a.out, dg.at(), sums.at(a.bias));
			if (l == 0) break;
			Array below(B, n * a.in);
			B.product({ n, a.in, a.out, a.out, 1, 1, a.in }, d.at(), w.at(a.weight), nullptr, below.at());
			const State& s = states[l - 1];
			const Array& first = as(s.first, B, first_space);
			B.back(rows.points * a.in, first.at(), below.at());
			if (n > rows.points) {
				const Array &second = as(s.second, B, second_space), &third = as(s.third, B, third_space), &z = as(s.z, B, z_space);
				for (int c = 0; c < 2; ++c) if (rows.order[std::size_t(c)]) {
					const std::size_t one = rows.first(c, 1) * a.in, two = one + rows.inner * a.in;
					const bool both = rows.order[std::size_t(c)] == 2;
					B.back_derived(rows.inner * a.in, first.at(), second.at(), third.at(), z.at(one), both ? z.at(two) : nullptr, below.at(), below.at(one), both ? below.at(two) : nullptr);
				}
			}
			d = std::move(below);
		}
		convert(size_, G, sums.at(), O, gradient.at());
		O.divide(size_, gradient.at(), by, gradient.at());
	}

	const Roles roles;
	const Shape shape;

private:
	struct Layer { std::size_t in, out, weight, bias; };                // the places of its parameters
	struct State { const Array* input = nullptr; Array z, y, first, second, third; };
	std::size_t size_ = 0;
	std::vector<Layer> layers;
	std::vector<State> states;
	Rows shown;
	Array forward_weight, backward_weight, space, delta_space, input_space, first_space, second_space, third_space, z_space;
};
