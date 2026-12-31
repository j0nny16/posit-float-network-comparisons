// story.cpp: a small language model of llama2.c (Andrej Karpathy, MIT license), stories15M or stories260K, run on stories
// it has not seen, with its numbers rounded to other formats. For every format: the mean loss of the next token, how
// often its most likely next token is the one of float32, and a story it writes itself.
//
//   story <format> [<format> ...] [--model data/stories/stories15M.bin] [--tokens data/stories/tokenizer.bin]
//         [--text data/stories/TinyStoriesV2-GPT4-valid.txt] [--stories 100] [--everywhere] [--write 100] [--threads 6]
//         [--ids file] [--theta 10000] [--each]
//
// --ids: tokens instead of a text, for models with another vocabulary. As many int32 for every sequence as the model says
// for its longest one, the first of them begins the text and is not told. --theta: the base of RoPE. tools/smollm.py
// makes both files from SmolLM2. --each: prints the loss of every single sequence too, to see how much they scatter.
//
// Formats: float32 and the names of rounded/formats.hpp in PositNN (posit16_1, posit8_2t, posit4_0m, mxfp4, nvfp4 ...),
// bfloat16 and float16. <weights>-<activations> gives each its own format, for example posit4_0m-posit8_1t.
//
// Without --everywhere only the linear layers are rounded, as in the papers on MX: their weights, with blocks along the
// inputs, and what goes into them. Attention, normalization, the activation function and the residual stream stay
// float32. With --everywhere every number the model keeps is rounded: weights, activations, the residual stream, keys
// and values, attention, every result of a function. Sums of products are taken in double and rounded once, as with a
// quire; so are the other sums. Only for formats without scales.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <filesystem>
#include <sstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef __AVX__
#include <immintrin.h>
#endif
#include <positnn/rounded/formats.hpp>
#include "../halves.hpp"

namespace {

struct Config { int dim, hidden, layers, heads, kv_heads, vocab, seq; };

// The weights in the order of llama2.c
struct Model {
	Config c{};
	bool shared = true;                                   // the output layer is the embedding
	std::vector<float> all;
	std::size_t embedding = 0, rms_att = 0, wq = 0, wk = 0, wv = 0, wo = 0, rms_ffn = 0, w1 = 0, w2 = 0, w3 = 0, rms_final = 0, cls = 0;
	double theta = 10000;                                 // of RoPE
	int kv_dim() const { return c.dim * c.kv_heads / c.heads; }
	int head() const { return c.dim / c.heads; }
	const float* at(std::size_t i) const { return all.data() + i; }
};

[[noreturn]] void stop(const std::string& what) { std::fprintf(stderr, "%s\n", what.c_str()); std::exit(2); }

Model load(const std::string& name) {
	std::ifstream f(name, std::ios::binary);
	if (!f) stop("cannot open " + name + ", see tools/fetch.sh");
	Model m;
	f.read(reinterpret_cast<char*>(&m.c), sizeof m.c);
	m.shared = m.c.vocab > 0;
	m.c.vocab = std::abs(m.c.vocab);
	const auto size = std::filesystem::file_size(name) - sizeof m.c;
	m.all.resize(size / sizeof(float));
	f.read(reinterpret_cast<char*>(m.all.data()), std::streamsize(m.all.size() * sizeof(float)));
	if (!f) stop(name + " is too short");
	const std::size_t d = std::size_t(m.c.dim), h = std::size_t(m.c.hidden), L = std::size_t(m.c.layers), kv = std::size_t(m.kv_dim()), hs = std::size_t(m.head());
	std::size_t p = 0;
	const auto take = [&](std::size_t n) { const std::size_t at = p; p += n; return at; };
	m.embedding = take(std::size_t(m.c.vocab) * d);
	m.rms_att = take(L * d);
	m.wq = take(L * d * d);
	m.wk = take(L * d * kv);
	m.wv = take(L * d * kv);
	m.wo = take(L * d * d);
	m.rms_ffn = take(L * d);
	m.w1 = take(L * d * h);
	m.w2 = take(L * h * d);
	m.w3 = take(L * d * h);
	m.rms_final = take(d);
	take(std::size_t(m.c.seq) * hs);                      // two tables for RoPE that llama2.c no longer uses
	m.cls = m.shared ? m.embedding : take(std::size_t(m.c.vocab) * d);
	if (p > m.all.size()) stop(name + " is too short for its configuration");
	return m;
}

// The tokens of llama2.c: byte pair encoding with the scores of its vocabulary
struct Tokenizer {
	std::vector<std::string> pieces;
	std::vector<float> scores;
	std::unordered_map<std::string, int> index;
	Tokenizer(const std::string& name, int vocab) {
		std::ifstream f(name, std::ios::binary);
		if (!f) stop("cannot open " + name + ", see tools/fetch.sh");
		int longest = 0;
		f.read(reinterpret_cast<char*>(&longest), sizeof longest);
		for (int i = 0; i < vocab; ++i) {
			float score = 0;
			int length = 0;
			f.read(reinterpret_cast<char*>(&score), sizeof score);
			f.read(reinterpret_cast<char*>(&length), sizeof length);
			std::string s(std::size_t(std::max(length, 0)), '\0');
			f.read(s.data(), length);
			if (!f) stop(name + " is too short");
			pieces.push_back(s);
			scores.push_back(score);
			index.emplace(s, i);
		}
	}
	// as encode() in run.c of llama2.c, without the tokens for beginning and end
	std::vector<int> encode(const std::string& text) const {
		std::vector<int> t;
		if (text.empty()) return t;
		t.push_back(index.at(" "));
		for (std::size_t i = 0; i < text.size();) {
			std::size_t n = 1;
			while (n < 4 && i + n < text.size() && (static_cast<unsigned char>(text[i + n]) & 0xC0) == 0x80) ++n;
			const auto found = index.find(text.substr(i, n));
			if (found != index.end()) t.push_back(found->second);
			else for (std::size_t k = 0; k < n; ++k) t.push_back(int(static_cast<unsigned char>(text[i + k])) + 3);
			i += n;
		}
		for (;;) {
			float best = -1e10f;
			int where = -1, merged = -1;
			for (std::size_t i = 0; i + 1 < t.size(); ++i) {
				const auto found = index.find(pieces[std::size_t(t[i])] + pieces[std::size_t(t[i + 1])]);
				if (found != index.end() && scores[std::size_t(found->second)] > best) { best = scores[std::size_t(found->second)]; where = int(i); merged = found->second; }
			}
			if (where < 0) break;
			t[std::size_t(where)] = merged;
			t.erase(t.begin() + where + 1);
		}
		return t;
	}
	std::string decode(int previous, int token) const {
		std::string s = pieces[std::size_t(token)];
		if (previous == 1 && !s.empty() && s[0] == ' ') s.erase(0, 1);
		unsigned byte = 0;
		if (s.size() == 6 && std::sscanf(s.c_str(), "<0x%02X>", &byte) == 1) s = std::string(1, char(byte));
		return s;
	}
};

// What is rounded, and to what
struct Rounding {
	rounded::Format weights, activations;
	bool everywhere = false;
	std::string name;
	// one number the model keeps
	float keep(double x) const {
		if (!everywhere) return float(x);
		const float f = float(x);
		if (activations.elements) return activations.elements->round(f);
		if (activations.rounding) return std::isfinite(f) ? activations.rounding(f) : f;
		return f;
	}
	// what goes into a linear layer
	void input(float* x, std::size_t n) const { rounded::round(activations, 1, n, 1, x, x); }
};

Rounding parse(const std::string& name, bool everywhere) {
	Rounding r;
	r.name = name + (everywhere ? " everywhere" : "");
	r.everywhere = everywhere;
	const auto dash = name.find('-');
	r.weights = rounded::parse_format(name.substr(0, dash));
	r.activations = rounded::parse_format(dash == std::string::npos ? name : name.substr(dash + 1));
	if (everywhere && (r.weights.scale != rounded::Scale::none || r.activations.scale != rounded::Scale::none))
		throw std::invalid_argument(name + ": --everywhere is only for formats without scales");
	return r;
}

// The weights in the format: every matrix of every layer is a tensor of its own, with blocks along its inputs. The
// vectors of the normalizations only with --everywhere
Model rounded_model(const Model& m, const Rounding& r, unsigned threads) {
	Model out = m;
	const std::size_t d = std::size_t(m.c.dim), h = std::size_t(m.c.hidden), L = std::size_t(m.c.layers), kv = std::size_t(m.kv_dim());
	std::vector<std::function<void()>> parts;            // one for every matrix, for the threads
	const auto matrices = [&](std::size_t at, std::size_t count, std::size_t rows, std::size_t inputs) {
		for (std::size_t i = 0; i < count; ++i) {
			float* const w = out.all.data() + at + i * rows * inputs;
			parts.push_back([=, &r] { rounded::round(r.weights, rows, inputs, 1, w, w); });
		}
	};
	matrices(m.embedding, 1, std::size_t(m.c.vocab), d);
	if (!m.shared) matrices(m.cls, 1, std::size_t(m.c.vocab), d);
	matrices(m.wq, L, d, d);
	matrices(m.wk, L, kv, d);
	matrices(m.wv, L, kv, d);
	matrices(m.wo, L, d, d);
	matrices(m.w1, L, h, d);
	matrices(m.w2, L, d, h);
	matrices(m.w3, L, h, d);
	std::atomic<std::size_t> next{ 0 };
	std::vector<std::thread> workers;
	for (unsigned t = 0; t < threads; ++t) workers.emplace_back([&] { for (std::size_t i; (i = next++) < parts.size();) parts[i](); });
	for (std::thread& w : workers) w.join();
	if (r.everywhere) for (const std::size_t at : { m.rms_att, m.rms_ffn })
		for (std::size_t i = 0; i < L * d; ++i) out.all[at + i] = r.keep(out.all[at + i]);
	if (r.everywhere) for (std::size_t i = 0; i < d; ++i) out.all[m.rms_final + i] = r.keep(out.all[m.rms_final + i]);
	return out;
}

// So many positions of a text go through the model together: every matrix is then read once for all of them, not once for each
constexpr int together = 32;

// What one sequence needs while it runs. All but the keys and values once for every position that is computed together
struct State {
	std::vector<float> x, xb, xb2, hb, hb2, q, key, value, att, logits;
	explicit State(const Model& m) {
		const std::size_t T = std::size_t(together), d = T * std::size_t(m.c.dim), kv = std::size_t(m.kv_dim()), cache = std::size_t(m.c.layers) * std::size_t(m.c.seq) * kv;
		x.resize(d); xb.resize(d); xb2.resize(d); q.resize(d);
		hb.resize(T * std::size_t(m.c.hidden)); hb2.resize(T * std::size_t(m.c.hidden));
		key.resize(cache); value.resize(cache);
		att.resize(std::size_t(m.c.seq));
		logits.resize(T * std::size_t(m.c.vocab));
	}
};

// The sum of products in double, taken in 16 parts at once
double dot(const float* a, const float* b, int n) {
	[[maybe_unused]] typedef float Four __attribute__((vector_size(16), aligned(4), may_alias));
	typedef double Wide __attribute__((vector_size(32)));
	Wide part[4] = {};
#ifdef __AVX__
	const auto at = [](const float* p) { return Wide(_mm256_cvtps_pd(_mm_loadu_ps(p))); };      // g++ 13 makes slow code of the line below
#else
	const auto at = [](const float* p) { return __builtin_convertvector(*reinterpret_cast<const Four*>(p), Wide); };
#endif
	int j = 0;
	for (; j + 16 <= n; j += 16) {
		part[0] += at(a + j) * at(b + j);
		part[1] += at(a + j + 4) * at(b + j + 4);
		part[2] += at(a + j + 8) * at(b + j + 8);
		part[3] += at(a + j + 12) * at(b + j + 12);
	}
	const Wide all = (part[0] + part[1]) + (part[2] + part[3]);
	double sum = (all[0] + all[1]) + (all[2] + all[3]);
	for (; j < n; ++j) sum += double(a[j]) * double(b[j]);
	return sum;
}

// out[t] = W x[t] for `count` positions, with W[rows][n]
void matmul(float* out, const float* x, const float* w, int n, int rows, int count, const Rounding& r) {
	for (int i = 0; i < rows; ++i) {
		const float* const row = w + std::size_t(i) * std::size_t(n);
		for (int t = 0; t < count; ++t) out[std::size_t(t) * std::size_t(rows) + std::size_t(i)] = r.keep(dot(row, x + std::size_t(t) * std::size_t(n), n));
	}
}

void rmsnorm(float* out, const float* x, const float* weight, int n, const Rounding& r) {
	double squares = 0;
	for (int j = 0; j < n; ++j) squares += double(x[j]) * double(x[j]);
	const float factor = r.keep(1.0 / std::sqrt(squares / n + 1e-5));
	for (int j = 0; j < n; ++j) out[j] = r.keep(double(weight[j]) * double(r.keep(double(factor) * double(x[j]))));
}

void softmax(float* x, int n, const Rounding& r) {
	float most = x[0];
	for (int i = 1; i < n; ++i) most = std::fmax(most, x[i]);
	double sum = 0;
	for (int i = 0; i < n; ++i) { x[i] = r.keep(std::exp(double(x[i]) - double(most))); sum += double(x[i]); }
	const float all = r.keep(sum);
	for (int i = 0; i < n; ++i) x[i] = r.keep(double(x[i]) / double(all));
}

// The logits after each of `count` tokens (at most `together`), the first of them at position `pos`, as forward() in run.c of llama2.c
float* forward(const Model& m, const Rounding& r, State& s, const int* tokens, int count, int pos) {
	const Config& c = m.c;
	const int dim = c.dim, kv_dim = m.kv_dim(), kv_mul = c.heads / c.kv_heads, hs = m.head();
	const std::size_t dd = std::size_t(dim), kk = std::size_t(kv_dim), hh = std::size_t(c.hidden), T = std::size_t(count);
	for (std::size_t t = 0; t < T; ++t) std::copy_n(m.at(m.embedding) + std::size_t(tokens[t]) * dd, dd, s.x.begin() + std::ptrdiff_t(t * dd));
	for (int l = 0; l < c.layers; ++l) {
		const std::size_t L = std::size_t(l), offset = L * std::size_t(c.seq) * kk;
		for (std::size_t t = 0; t < T; ++t) {
			rmsnorm(&s.xb[t * dd], &s.x[t * dd], m.at(m.rms_att + L * dd), dim, r);
			r.input(&s.xb[t * dd], dd);
		}
		float* const keys = s.key.data() + offset + std::size_t(pos) * kk;
		matmul(s.q.data(), s.xb.data(), m.at(m.wq + L * dd * dd), dim, dim, count, r);
		matmul(keys, s.xb.data(), m.at(m.wk + L * dd * kk), dim, kv_dim, count, r);
		matmul(s.value.data() + offset + std::size_t(pos) * kk, s.xb.data(), m.at(m.wv + L * dd * kk), dim, kv_dim, count, r);
		for (std::size_t t = 0; t < T; ++t) for (int i = 0; i < dim; i += 2) {
			const double frequency = 1.0 / std::pow(m.theta, double(float(i % hs) / float(hs))), angle = double(pos + int(t)) * frequency;
			const double cosine = r.keep(std::cos(angle)), sine = r.keep(std::sin(angle));
			for (int which = 0; which < (i < kv_dim ? 2 : 1); ++which) {
				float* const vec = which == 0 ? &s.q[t * dd] : keys + t * kk;
				const double a = vec[i], b = vec[i + 1];
				vec[i] = r.keep(a * cosine - b * sine);
				vec[i + 1] = r.keep(a * sine + b * cosine);
			}
		}
		for (std::size_t t = 0; t < T; ++t) {
			const int here = pos + int(t);
			for (int h = 0; h < c.heads; ++h) {
				const float* const qh = &s.q[t * dd] + h * hs;
				const std::size_t head = offset + std::size_t(h / kv_mul) * std::size_t(hs);
				float* const att = s.att.data();
				for (int u = 0; u <= here; ++u) {
					const double score = dot(qh, s.key.data() + head + std::size_t(u) * kk, hs);
					att[u] = r.keep(score / std::sqrt(double(hs)));
				}
				softmax(att, here + 1, r);
				float* const out = &s.xb[t * dd] + h * hs;
				for (int i = 0; i < hs; ++i) {
					double sum = 0;
					for (int u = 0; u <= here; ++u) sum += double(att[u]) * double(s.value[head + std::size_t(u) * kk + std::size_t(i)]);
					out[i] = r.keep(sum);
				}
			}
			r.input(&s.xb[t * dd], dd);
		}
		matmul(s.xb2.data(), s.xb.data(), m.at(m.wo + L * dd * dd), dim, dim, count, r);
		for (std::size_t i = 0; i < T * dd; ++i) s.x[i] = r.keep(double(s.x[i]) + double(s.xb2[i]));
		for (std::size_t t = 0; t < T; ++t) {
			rmsnorm(&s.xb[t * dd], &s.x[t * dd], m.at(m.rms_ffn + L * dd), dim, r);
			r.input(&s.xb[t * dd], dd);
		}
		matmul(s.hb.data(), s.xb.data(), m.at(m.w1 + L * dd * hh), dim, c.hidden, count, r);
		matmul(s.hb2.data(), s.xb.data(), m.at(m.w3 + L * dd * hh), dim, c.hidden, count, r);
		for (std::size_t i = 0; i < T * hh; ++i) {
			const double a = s.hb[i];
			s.hb[i] = r.keep(double(r.keep(a / (1.0 + std::exp(-a)))) * double(s.hb2[i]));
		}
		for (std::size_t t = 0; t < T; ++t) r.input(&s.hb[t * hh], hh);
		matmul(s.xb.data(), s.hb.data(), m.at(m.w2 + L * hh * dd), c.hidden, dim, count, r);
		for (std::size_t i = 0; i < T * dd; ++i) s.x[i] = r.keep(double(s.x[i]) + double(s.xb[i]));
	}
	for (std::size_t t = 0; t < T; ++t) {
		rmsnorm(&s.x[t * dd], &s.x[t * dd], m.at(m.rms_final), dim, r);
		r.input(&s.x[t * dd], dd);
	}
	matmul(s.logits.data(), s.x.data(), m.at(m.cls), dim, c.vocab, count, r);
	return s.logits.data();
}

int most_likely(const float* logits, int n) {
	int best = 0;
	for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
	return best;
}

// The stories of the file, separated by <|endoftext|>. The file of TinyStories begins in the middle of one, so the part
// before the first separator is left out
std::vector<std::string> stories(const std::string& name, std::size_t count) {
	std::ifstream f(name);
	if (!f) stop("cannot open " + name + ", see tools/fetch.sh");
	std::stringstream all;
	all << f.rdbuf();
	const std::string text = all.str(), end = "<|endoftext|>";
	std::vector<std::string> found;
	const std::size_t begin = text.find(end);
	for (std::size_t at = begin == std::string::npos ? 0 : begin + end.size(); at < text.size() && found.size() < count;) {
		std::size_t next = text.find(end, at);
		if (next == std::string::npos) next = text.size();
		std::string s = text.substr(at, next - at);
		const std::size_t first = s.find_first_not_of(" \n\r\t"), last = s.find_last_not_of(" \n\r\t");
		if (first != std::string::npos) found.push_back(s.substr(first, last - first + 1));
		at = next + end.size();
	}
	return found;
}

struct Result { double loss = 0; std::size_t tokens = 0, same = 0, finite = 0; };

}

int main(int argc, char** argv) {
	std::string ids_name;
	double theta = 10000;
	std::string folder = std::string(PROJECT_FOLDER) + "/data/stories/", model_name = folder + "stories15M.bin", tokens_name = folder + "tokenizer.bin",
		text_name = folder + "TinyStoriesV2-GPT4-valid.txt";
	std::size_t count = 100, write = 100;
	unsigned threads = std::max(1u, std::thread::hardware_concurrency() / 2);
	bool everywhere = false, each = false;
	std::vector<std::string> names;
	for (int i = 1; i < argc; ++i) {
		const std::string a = argv[i];
		if (a == "--everywhere") { everywhere = true; continue; }
		if (a == "--each") { each = true; continue; }
		if (a.rfind("--", 0) != 0) { names.push_back(a); continue; }
		if (i + 1 == argc) stop("a value is missing after " + a);
		const std::string v = argv[++i];
		if (a == "--model") model_name = v;
		else if (a == "--tokens") tokens_name = v;
		else if (a == "--text") text_name = v;
		else if (a == "--ids") ids_name = v;
		else if (a == "--theta") theta = std::strtod(v.c_str(), nullptr);
		else if (a == "--stories") count = std::strtoul(v.c_str(), nullptr, 10);
		else if (a == "--write") write = std::strtoul(v.c_str(), nullptr, 10);
		else if (a == "--threads") threads = unsigned(std::max(1l, std::strtol(v.c_str(), nullptr, 10)));
		else stop("story <format> [<format> ...] [--model file] [--tokens file] [--text file] [--stories 100] [--everywhere] [--write 100] [--threads n] [--ids file] [--theta x] [--each]");
	}
	if (names.empty()) stop("story <format> [<format> ...]: float32, bfloat16, float16, posit16_1, posit8_2t, mxfp4, nvfp4, ... see the top of story.cpp");
	add_halves();
	Model model = load(model_name);
	model.theta = theta;
	std::optional<Tokenizer> tokenizer;
	std::vector<std::vector<int>> sequences;
	if (!ids_name.empty()) {
		std::ifstream f(ids_name, std::ios::binary);
		if (!f) stop("cannot open " + ids_name);
		write = 0;
		std::vector<int> t(std::size_t(model.c.seq));
		while (sequences.size() < count && f.read(reinterpret_cast<char*>(t.data()), std::streamsize(t.size() * sizeof(int)))) {
			for (const int id : t) if (id < 0 || id >= model.c.vocab) stop(ids_name + " does not belong to this model");
			sequences.push_back(t);
		}
		if (sequences.empty()) stop(ids_name + " is too short");
	}
	else tokenizer.emplace(tokens_name, model.c.vocab);
	if (tokenizer) for (const std::string& s : stories(text_name, count)) {
		std::vector<int> t = tokenizer->encode(s);
		t.insert(t.begin(), 1);
		if (t.size() > std::size_t(model.c.seq)) t.resize(std::size_t(model.c.seq));
		sequences.push_back(std::move(t));
	}
	std::size_t total = 0;
	for (const auto& t : sequences) total += t.size() - 1;
	std::printf("%s: dim %d, hidden %d, %d layers, %d heads, vocabulary %d, %zu stories with %zu tokens to tell\n",
		model_name.c_str(), model.c.dim, model.c.hidden, model.c.layers, model.c.heads, model.c.vocab, sequences.size(), total);

	// float32 first: its next tokens are what the others are compared with
	std::vector<std::vector<int>> reference(sequences.size());
	if (names.front() != "float32") names.insert(names.begin(), "float32");
	const std::string table = std::string(PROJECT_FOLDER) + "/results/story.csv";
	std::filesystem::create_directories(std::string(PROJECT_FOLDER) + "/results");
	double reference_loss = NAN;
	for (const std::string& name : names) {
		const Rounding r = parse(name, everywhere && name != "float32");
		const Model m = rounded_model(model, r, threads);
		const auto start = std::chrono::steady_clock::now();
		std::vector<Result> results(sequences.size());
		std::atomic<std::size_t> next{ 0 };
		const bool first = reference.front().empty();
		std::vector<std::thread> workers;
		for (unsigned w = 0; w < threads; ++w) workers.emplace_back([&] {
			State s(m);
			for (std::size_t k; (k = next++) < sequences.size();) {
				const std::vector<int>& t = sequences[k];
				Result& out = results[k];
				const float* all = nullptr;
				for (std::size_t pos = 0; pos + 1 < t.size(); ++pos) {
					const std::size_t part = pos % std::size_t(together);
					if (part == 0) all = forward(m, r, s, &t[pos], int(std::min(std::size_t(together), t.size() - 1 - pos)), int(pos));
					const float* const logits = all + part * std::size_t(m.c.vocab);
					double most = logits[0], sum = 0;
					for (int i = 1; i < m.c.vocab; ++i) most = std::fmax(most, double(logits[i]));
					for (int i = 0; i < m.c.vocab; ++i) sum += std::exp(double(logits[i]) - most);
					const double loss = std::log(sum) + most - double(logits[t[pos + 1]]);
					const int guess = most_likely(logits, m.c.vocab);
					if (first) reference[k].push_back(guess);
					out.same += guess == reference[k][pos];
					if (std::isfinite(loss)) { out.loss += loss; ++out.finite; }
					++out.tokens;
				}
			}
		});
		for (std::thread& w : workers) w.join();
		Result all;
		for (const Result& x : results) { all.loss += x.loss; all.tokens += x.tokens; all.same += x.same; all.finite += x.finite; }
		const double loss = all.finite == all.tokens ? all.loss / double(all.tokens) : NAN, seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		if (name == "float32") reference_loss = loss;
		std::printf("%-26s loss %.4f  (%+.4f)  perplexity %7.3f  same next token as float32 %6.2f %%  %.0f s\n", r.name.c_str(), loss, loss - reference_loss, std::exp(loss),
			100.0 * double(all.same) / double(all.tokens), seconds);
		if (all.finite != all.tokens) std::printf("    %zu of %zu losses are not finite\n", all.tokens - all.finite, all.tokens);
		if (each) {
			std::printf("    each");
			for (const Result& x : results) std::printf(" %.5f", x.finite == x.tokens ? x.loss / double(x.tokens) : NAN);
			std::printf("\n");
		}
		std::fflush(stdout);
		const bool fresh = !std::filesystem::exists(table);
		std::ofstream f(table, std::ios::app);
		if (fresh) f << "model,format,everywhere,stories,tokens,loss,same_next_token,not_finite,seconds\n";
		f << std::filesystem::path(model_name).filename().string() << ',' << name << ',' << (r.everywhere ? 1 : 0) << ',' << sequences.size() << ',' << all.tokens << ',' << loss << ','
		  << double(all.same) / double(all.tokens) << ',' << all.tokens - all.finite << ',' << seconds << '\n';
		if (write > 0) {
			State s(m);
			int token = 1;
			std::string text;
			std::vector<int> prompt = tokenizer->encode("Once upon a time");
			prompt.insert(prompt.begin(), 1);
			for (std::size_t pos = 0; pos + 1 < std::size_t(m.c.seq) && pos < write; ++pos) {
				const float* const logits = forward(m, r, s, &token, 1, int(pos));
				const int next_token = pos + 1 < prompt.size() ? prompt[pos + 1] : most_likely(logits, m.c.vocab);
				if (next_token == 1) break;
				text += tokenizer->decode(token, next_token);
				token = next_token;
			}
			std::printf("    %s\n", text.c_str());
		}
	}
	return 0;
}
