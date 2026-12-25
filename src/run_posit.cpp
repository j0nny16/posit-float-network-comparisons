// run_posit.cpp: one network with one posit type. CMake compiles it for every pair: NET (Classify), HEADER
// (classify.hpp), CLASSIFIES (true), BITS and ES, MAKE (the name of the function)
#include "device/start.hpp"
#include "posit_trainer.hpp"
#define TEXT_(x) #x
#define TEXT(x) TEXT_(x)
#include TEXT(HEADER)

namespace {
using T = Types<BITS, ES>;
class Run : public PositTrainer<NET, T, CLASSIFIES> {
public:
	Run(const Options& o, device::Session& s) : PositTrainer<NET, T, CLASSIFIES>(o), session(s) {}
	void report() const override { session.report(); }
private:
	device::Session& session;
};
}

std::unique_ptr<Trainer> MAKE(const Options& o) { return std::make_unique<Run>(o, device::start<T::Forward, T::Optimizer>()); }
