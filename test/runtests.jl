using OptimalTransport
using Pkg: Pkg
using ParallelTestRunner
using SafeTestsets

using Test

const GROUP = get(ENV, "GROUP", "All")

if GROUP == "All" || GROUP == "OptimalTransport"
    testsuite = ParallelTestRunner.find_tests(@__DIR__)
    filter!(test -> !startswith(first(test), "gpu/"), testsuite)
    ParallelTestRunner.runtests(OptimalTransport, Base.ARGS; testsuite = testsuite)
end

# CUDA requires Julia >= 1.6
if (GROUP == "All" || GROUP == "GPU") && VERSION >= v"1.6"
    # activate separate environment: CUDA can't be added to test/Project.toml since it
    # is not available on older Julia versions
    Pkg.activate("gpu")
    Pkg.instantiate()

    @safetestset "Simple GPU" begin
        include(joinpath("gpu", "simple_gpu.jl"))
    end
end
