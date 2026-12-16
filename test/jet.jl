using Test
using JET
using OptimalTransport

@testset "JET.jl" begin
    JET.test_package(OptimalTransport, target_modules = (OptimalTransport,))
end
