using Test
using Aqua
using OptimalTransport

@testset "Aqua.jl" begin
    Aqua.test_all(
        OptimalTransport;
        ambiguities = (exclude = [], broken = false),
        stale_deps = (ignore = Symbol[],),
        deps_compat = (ignore = Symbol[],),
        piracies = true,
        persistent_tasks = true,
    )
end
