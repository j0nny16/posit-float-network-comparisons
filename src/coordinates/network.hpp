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
// With wide ends the first and the last layer compute in the format of the optimizer in all roles: a coordinate with few bits
// would move the points themselves.
// Values that change their role are rounded to its format. The gradients are divided by the number of points at the end, in
// the format of the optimizer.
#include <array>
#include <cmath>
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
	bool wide_ends = false;
	double scale = 1;                                                   // see Network
};

// scale: the hidden layers behind the first one multiply with their weights and biases times this power of two, and the sine
// takes as much less of omega. Mathematically nothing changes, and with floats no bit does. But with omega = 30 the weights
// are about 0.01 and the sums about 0.03, where posits have fewer bits than close to 1. Those of the first layer are not small
class Network {
public:
	Network(const Roles& r, const Shape& s) : roles(r), shape(s) {
		int power = 0;
		if (std::frexp(s.scale, &power) != 0.5 || (s.scale != 1 && s.activation != Activation::sine)) throw std::invalid_argument("The scale has to be a power of two, and is for the sine only");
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
	const Numbers& input_format() const { return format(0, roles.forward); }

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

	// input: [rows][inputs] in input_format(). The result stays valid until the next call
	const Array& forward(const Rows& rows, const Array& input, const Array& weight, bool keep = true) {
		const std::size_t n = rows.count(), derived = n - rows.points;
		if (keep) shown = rows;
		const Array* x = &input;
		for (std::size_t l = 0; l < layers.size(); ++l) {
			const Layer& a = layers[l];
			State& s = states[l];
			const Numbers& F = format(l, roles.forward);
			const Array& w = as(multiplied(weight), F, forward_weight);
			x = &as(*x, F, s.converted);
			s.input = x;
			s.z.resize(F, n * a.out);
			F.product({ rows.points, a.out, a.in, a.in, 1, a.in, 1 }, x->at(), w.at(a.weight), w.at(a.bias), s.z.at());
			if (derived) F.product({ derived, a.out, a.in, a.in, 1, a.in, 1 }, x->at(rows.points * a.in), w.at(a.weight), nullptr, s.z.at(rows.points * a.out));
			if (l + 1 == layers.size()) return s.z;
			const std::size_t m = rows.points * a.out, inner = rows.inner * a.out;
			s.y.resize(F, n * a.out);
			s.first.resize(F, m);
			if (derived) { s.second.resize(F, m); s.third.resize(F, m); }
			F.activate(shape.activation, l == 0 ? shape.first_omega : shape.omega / shape.scale, m, s.z.at(), s.y.at(), s.first.at(), derived ? s.second.at() : nullptr, derived ? s.third.at() : nullptr);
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
		const Numbers& O = *roles.optimizer;
		const Rows& rows = shown;
		const std::size_t n = rows.count();
		gradient.resize(O, size_);
		Array d = delta;
		for (std::size_t l = layers.size(); l-- > 0;) {
			const Layer& a = layers[l];
			const Numbers &B = format(l, roles.backward), &G = format(l, roles.gradient);
			if (&d.type() != &B) d = Array(as(d, B, space));
			const Array &dg = as(d, G, delta_space), &xg = as(*states[l].input, G, input_space);
			sums.resize(G, (a.in + 1) * a.out);
			G.product({ a.out, a.in, n, 1, a.out, 1, a.in }, dg.at(), xg.at(), nullptr, sums.at());
			G.column_sums(rows.points, a.out, dg.at(), sums.at(a.in * a.out));
			convert(sums.size(), G, sums.at(), O, gradient.at(a.weight));
			if (l == 0) break;
			const Array& w = as(multiplied(weight), B, backward_weight);
			Array below(B, n * a.in);
			B.product({ n, a.in, a.out, a.out, 1, 1, a.in }, d.at(), w.at(a.weight), nullptr, below.at());
			const State& s = states[l - 1];
			const Numbers& A = format(l - 1, roles.backward);           // the activation belongs to the layer below
			if (&A != &B) below = Array(as(below, A, space));
			const Array& first = as(s.first, A, first_space);
			A.back(rows.points * a.in, first.at(), below.at());
			if (n > rows.points) {
				const Array &second = as(s.second, A, second_space), &third = as(s.third, A, third_space), &z = as(s.z, A, z_space);
				for (int c = 0; c < 2; ++c) if (rows.order[std::size_t(c)]) {
					const std::size_t one = rows.first(c, 1) * a.in, two = one + rows.inner * a.in;
					const bool both = rows.order[std::size_t(c)] == 2;
					A.back_derived(rows.inner * a.in, first.at(), second.at(), third.at(), z.at(one), both ? z.at(two) : nullptr, below.at(), below.at(one), both ? below.at(two) : nullptr);
				}
			}
			d = std::move(below);
		}
		if (shape.scale != 1) O.scale(layers.back().weight - layers[1].weight, gradient.at(layers[1].weight), shape.scale, gradient.at(layers[1].weight));
		O.divide(size_, gradient.at(), by, gradient.at());
	}

	const Roles roles;
	const Shape shape;

private:
	struct Layer { std::size_t in, out, weight, bias; };                // the places of its parameters
	struct State { const Array* input = nullptr; Array converted, z, y, first, second, third; };
	const Numbers& format(std::size_t layer, const Numbers* role) const { return shape.wide_ends && (layer == 0 || layer + 1 == layers.size()) ? *roles.optimizer : *role; }
	const Array& multiplied(const Array& weight) {
		if (shape.scale == 1) return weight;
		scaled = weight;
		weight.type().scale(layers.back().weight - layers[1].weight, weight.at(layers[1].weight), shape.scale, scaled.at(layers[1].weight));
		return scaled;
	}
	std::size_t size_ = 0;
	std::vector<Layer> layers;
	std::vector<State> states;
	Rows shown;
	Array scaled, forward_weight, backward_weight, sums, space, delta_space, input_space, first_space, second_space, third_space, z_space;
};
