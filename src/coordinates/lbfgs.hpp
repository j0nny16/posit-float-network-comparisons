#pragma once
// lbfgs.hpp: the L-BFGS method with a line search for the strong Wolfe conditions, step by step like that of PyTorch
// (torch.optim.LBFGS, line_search_fn="strong_wolfe"), but without tolerances: it ends when a step cannot lower the loss any
// more, also not from an empty history. That is the point where the format of the numbers stops the training.
//
// All vectors, their products and the loss are in the format of the optimizer. The few single numbers that steer the search
// are doubles, as in PyTorch
#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <iostream>
#include "numbers.hpp"

inline void write_array(std::ostream& out, const Array& a) { const std::uint64_t n = a.size(); out.write(reinterpret_cast<const char*>(&n), 8); if (n) out.write(static_cast<const char*>(a.at()), std::streamsize(a.bytes())); }
inline void read_array(std::istream& in, const Numbers& type, Array& a) {
	std::uint64_t n = 0;
	in.read(reinterpret_cast<char*>(&n), 8);
	if (!in || n > (std::uint64_t(1) << 32)) throw std::runtime_error("The saved state is damaged");
	a = Array(type, n);
	if (n) in.read(static_cast<char*>(a.at()), std::streamsize(a.bytes()));
}
template<class T> void write_value(std::ostream& out, const T& x) { out.write(reinterpret_cast<const char*>(&x), sizeof x); }
template<class T> void read_value(std::istream& in, T& x) { in.read(reinterpret_cast<char*>(&x), sizeof x); if (!in) throw std::runtime_error("The saved state is damaged"); }

class Lbfgs {
public:
	using Function = std::function<double(const Array& weight, Array& gradient)>;
	Lbfgs(const Numbers& type, std::size_t size, std::size_t history = 100) : O(type), size(size), most(history) {}

	std::uint64_t steps = 0, evaluations = 0;
	double loss = 0;
	bool ended = false;

	void step(Array& weight, const Function& f) {
		if (gradient.empty()) { loss = evaluate(f, weight, gradient); }
		if (ended || !std::isfinite(loss)) { ended = true; return; }
		if (pairs.empty() && previous.empty()) direction = scaled(gradient, -1);
		else if (!previous.empty()) {
			Array y(O, size), s = scaled(direction, length);
			O.combine(size, previous.at(), -1, gradient.at(), 1, y.at());
			const double ys = O.dot(size, y.at(), s.at()), yy = O.dot(size, y.at(), y.at());
			if (ys > 1e-10 * yy && yy > 0) {
				if (pairs.size() == most) pairs.pop_front();
				diagonal = ys / yy;
				pairs.push_back({ std::move(s), std::move(y), 1 / ys });
			}
			std::vector<double> alpha(pairs.size());
			Array q = scaled(gradient, -1);
			for (std::size_t i = pairs.size(); i-- > 0;) {
				alpha[i] = O.dot(size, pairs[i].s.at(), q.at()) * pairs[i].inverse;
				O.combine(size, pairs[i].y.at(), -alpha[i], q.at(), 1, q.at());
			}
			O.scale(size, q.at(), diagonal, q.at());
			for (std::size_t i = 0; i < pairs.size(); ++i) {
				const double beta = O.dot(size, pairs[i].y.at(), q.at()) * pairs[i].inverse;
				O.combine(size, pairs[i].s.at(), alpha[i] - beta, q.at(), 1, q.at());
			}
			direction = std::move(q);
		}
		double sum = 0;
		if (pairs.empty()) for (const double g : gradient.values()) sum += std::fabs(g);
		length = pairs.empty() ? std::min(1.0, 1 / sum) : 1.0;
		const double slope = O.dot(size, gradient.at(), direction.at());
		previous = gradient;
		const double before = loss;
		if (slope < 0) search(weight, f, slope);
		++steps;
		if (!(slope < 0) || length == 0 || !(loss < before)) {
			// from the start again, and if that was one already, this is the end
			ended = pairs.empty();
			pairs.clear();
			previous = Array();
		}
	}

	void write(std::ostream& out) const {
		write_value(out, steps); write_value(out, evaluations); write_value(out, loss); write_value(out, ended); write_value(out, length); write_value(out, diagonal);
		for (const Array* a : { &gradient, &previous, &direction }) write_array(out, a->empty() ? Array(O, 0) : *a);
		write_value(out, std::uint64_t(pairs.size()));
		for (const Pair& p : pairs) { write_array(out, p.s); write_array(out, p.y); write_value(out, p.inverse); }
	}
	void read(std::istream& in) {
		read_value(in, steps); read_value(in, evaluations); read_value(in, loss); read_value(in, ended); read_value(in, length); read_value(in, diagonal);
		for (Array* a : { &gradient, &previous, &direction }) read_array(in, O, *a);
		std::uint64_t n = 0;
		read_value(in, n);
		pairs.clear();
		for (std::uint64_t i = 0; i < n; ++i) { pairs.emplace_back(); read_array(in, O, pairs.back().s); read_array(in, O, pairs.back().y); read_value(in, pairs.back().inverse); }
	}

private:
	struct Pair { Array s, y; double inverse = 0; };
	struct Point { double at, loss, slope; Array gradient; };

	Array scaled(const Array& x, double by) const { Array y(O, size); O.scale(size, x.at(), by, y.at()); return y; }
	double evaluate(const Function& f, const Array& weight, Array& g) { ++evaluations; return f(weight, g); }

	// The minimum of the cubic through two points with their slopes, within bounds
	static double cubic(const Point& a, const Point& b, double low, double high) {
		const Point &l = a.at <= b.at ? a : b, &r = a.at <= b.at ? b : a;
		const double d1 = l.slope + r.slope - 3 * (l.loss - r.loss) / (l.at - r.at), square = d1 * d1 - l.slope * r.slope;
		if (!(square >= 0)) return (low + high) / 2;
		const double d2 = std::sqrt(square);
		return std::min(std::max(r.at - (r.at - l.at) * ((r.slope + d2 - d1) / (r.slope - l.slope + 2 * d2)), low), high);
	}

	void search(Array& weight, const Function& f, double slope) {
		constexpr double c1 = 1e-4, c2 = 0.9;
		constexpr int limit = 25;
		const double start = loss, widest = O.largest(size, direction.at());
		Array place(O, size);
		const auto look = [&](double t) {
			Point p{ t, 0, 0, Array() };
			O.combine(size, direction.at(), t, weight.at(), 1, place.at());
			p.loss = evaluate(f, place, p.gradient);
			p.slope = O.dot(size, p.gradient.at(), direction.at());
			return p;
		};
		Point last{ 0, loss, slope, gradient }, now = look(length);
		std::vector<Point> bracket;
		bool done = false;
		int n = 0;
		for (; n < limit; ++n) {
			if (now.loss > start + c1 * now.at * slope || (n > 1 && now.loss >= last.loss) || !std::isfinite(now.loss)) { bracket = { last, now }; break; }
			if (std::fabs(now.slope) <= -c2 * slope) { bracket = { now }; done = true; break; }
			if (now.slope >= 0) { bracket = { last, now }; break; }
			const double t = cubic(last, now, now.at + 0.01 * (now.at - last.at), now.at * 10);
			last = std::move(now);
			now = look(t);
		}
		if (n == limit) bracket = { Point{ 0, loss, slope, gradient }, now };
		std::size_t low = bracket[0].loss <= bracket.back().loss ? 0 : bracket.size() - 1;
		bool slow = false;
		for (; !done && n < limit; ++n) {
			const double left = std::min(bracket[0].at, bracket[1].at), right = std::max(bracket[0].at, bracket[1].at);
			if ((right - left) * widest < smallest) break;
			double t = std::isfinite(bracket[1 - low].loss) ? cubic(bracket[0], bracket[1], left, right) : (left + right) / 2;
			const double margin = 0.1 * (right - left);
			if (std::min(right - t, t - left) < margin) {
				if (slow || t >= right || t <= left) { t = std::fabs(t - right) < std::fabs(t - left) ? right - margin : left + margin; slow = false; }
				else slow = true;
			}
			else slow = false;
			Point p = look(t);
			if (p.loss > start + c1 * t * slope || p.loss >= bracket[low].loss || !std::isfinite(p.loss)) {
				bracket[1 - low] = std::move(p);
				low = bracket[0].loss <= bracket[1].loss ? 0 : 1;
			}
			else {
				if (std::fabs(p.slope) <= -c2 * slope) done = true;
				else if (p.slope * (bracket[1 - low].at - bracket[low].at) >= 0) bracket[1 - low] = bracket[low];
				bracket[low] = std::move(p);
			}
		}
		Point& best = bracket[low];
		length = best.at;
		if (length != 0) O.combine(size, direction.at(), length, weight.at(), 1, weight.at());
		loss = best.loss;
		gradient = std::move(best.gradient);
	}

	static constexpr double smallest = 1e-16;            // change of a weight that ends a search
	const Numbers& O;
	const std::size_t size, most;
	Array gradient, previous, direction;                 // previous: the gradient of the step before. Empty: no step yet
	double length = 0, diagonal = 1;
	std::deque<Pair> pairs;
};
