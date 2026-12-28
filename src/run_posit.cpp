// run_posit.cpp: one network with one posit type for every role. CMake compiles it for every pair: NET (Classify), HEADER
// (classify.hpp), CLASSIFIES (true), ROLES (bits and es of forward, backward, gradient and maybe the optimizer), MAKE (the name of
// the function)
#include "device/start.hpp"
#include "posit_trainer.hpp"
#define TEXT_(x) #x
#define TEXT(x) TEXT_(x)
#include TEXT(HEADER)

namespace {
using T = RoleTypes<ROLES>;
class Run : public PositTrainer<NET, T, CLASSIFIES> {
public:
	Run(const Options& o, device::Session& s) : PositTrainer<NET, T, CLASSIFIES>(o), session(s) {}
	void report() const override { session.report(); }
private:
	device::Session& session;
};
}

std::unique_ptr<Trainer> MAKE(const Options& o) { return std::make_unique<Run>(o, device::start<T::Forward, T::Backward, T::Gradient, T::Optimizer>()); }
