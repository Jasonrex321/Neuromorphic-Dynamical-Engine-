# Julia coding-rule compliance ledger

The 46 numbered rules approved in the implementation request are binding. Priority:
scientific correctness, reproducibility, clarity, then performance. `[C]` failures
stop the affected qualification/release and preserve diagnostics. `[H]` changes to
an established baseline require explicit approval and revalidation; work already
authorized does not require repeated permission. `[S]` exceptions need written
justification. Diagnostic output is never evidence of a passed release.

This is the design-to-evidence map, **not a declaration that tests have passed**.
The generated qualification and release reports record actual results and exact
source/environment identities. A changed source/environment invalidates cached
qualification. Baseline changes are never made automatically to obtain a pass.

| Rule | Tier | Requirement | Implementation/evidence |
|---|---|---|---|
| 1.1 | C | Explicit equation, ordering, units, parameters, origin, phase | Mathematical contract in README; `duffing!`; RHS/analytic tests |
| 1.2 | C | Preflight finite states/parameters, dimensions, times, tolerances, regime | `validate_case`, `validate_solver`, `load_config`; rejection tests |
| 1.3 | H | Approve changes to established scientific contract | Baseline fingerprint and approval policy; no automatic rewrites |
| 1.4 | S | Separate physical model from infrastructure | Model/types, solvers, diagnostics, storage, plotting modules |
| 2.1 | C | Preserve precision through computation and storage | Worker precision/type checks; solver source review; BigFloat HDF round-trip |
| 2.2 | C | Construct precise decimal inputs from strings/exact values | `number`; explicit binary-IVP lift; intended-input sensitivity test |
| 2.3 | C | Set precision before construction; no precision-sensitive module constants | Fixed-precision worker bootstrap; source audit |
| 2.4 | C | Never change precision/rounding concurrently | Isolated serial processes; no threaded numerical jobs |
| 2.5 | C | No fastmath or silent approximations | Relevant installed-source arithmetic audit; no fastmath in local numerical code |
| 2.6 | H | Approve precision/GPU/arithmetic changes to baseline | Frozen arithmetic metadata; no GPU backend or implicit mode changes |
| 2.7 | S | Generic numerical kernels and concrete appropriate constants | Parameterized state/parameters; Float64/BigFloat tests |
| 2.8 | S | Separate arithmetic precision and tolerance | Independent reference refinement comparisons |
| 3.1 | C | Maintained compatible packaged solver; no invented integrator | Manifest; package/source qualification; DP8/IRKGL16/Vern9 imports |
| 3.2 | C | Explicit tolerances with documented state scales | Scalar nondimensional budget; component-scale reporting |
| 3.3 | C | Successful retcode plus complete finite expected output | `capture_solution`; truncated/nonfinite/failure tests |
| 3.4 | C | Preserve failures; no concealed fallback/clipping | Structured FAIL result with trace; no automatic retries with changed settings |
| 3.5 | C | Output sampling does not constrain adaptive internal steps | Solver adapter contract and saved-value validation |
| 3.6 | S | Record step/iteration limits and termination | Solver configuration/statistics; adapter keyword allowlists |
| 4.1 | C | Convergence at exported sample times | Nested exact sample grid; reference and interpolation checks |
| 4.2 | C | Predeclared errors/horizon including near-zero floor | Configuration; margin-scaled component errors; indexing tests |
| 4.3 | C | Independent method/model checks | BigFloat method cross-checks; independently derived forced/unforced solutions |
| 4.4 | C | State interval of chaotic agreement | First-failure prefixes; no restart-based recertification |
| 4.5 | C | Physical limits and driven/damped energy balance | Conservative/damped/work diagnostics with fixed budgets |
| 4.6 | S | Analytic/equilibrium/nonlinear/failure-path tests | Qualification suite and automated tests |
| 4.7 | S | Sampling adequacy separate from integration accuracy | Value-only reconstruction and two-grid spectrum diagnostics |
| 5.1 | S | Functions, explicit configuration, no mutable globals | Module review; local state ownership |
| 5.2 | S | Concrete hot-path storage; appropriate API abstraction | Typed structs; numerical inference/storage tests |
| 5.3 | S | Mutation suffix/ownership; complete RHS assignment | `duffing!`, `work_duffing!`; input and aliasing tests |
| 5.4 | S | Deterministic side-effect-free RHS | Repeated-evaluation/input-immutability tests; source review |
| 5.5 | S | Warmed performance/allocation profiles by numeric type | BenchmarkTools profiles for Float64 and BigFloat |
| 5.6 | S | Bounds checks; unsafe exceptions require proof/tests | No local unsafe/inbounds annotations; bounds-enabled test command |
| 5.7 | S | No type piracy | No methods added to foreign functions/types; source review |
| 6.1 | C | Environment, runtime, complete source and dirty state | Manifest/config hashes, source archive, git diff/untracked inventory |
| 6.2 | C | Explicit RNG identity/seed and generated inputs | Xoshiro split families, stored assignments and case inputs |
| 6.3 | C | Independent parallel state/random streams | v1 serial only; owned integrator inputs; no shared mutable workers |
| 6.4 | H | Approve established dependency upgrades | Instantiate frozen Manifest; environment baseline check |
| 6.5 | S | Numerical reproducibility; no unproved bitwise promise | Repeat-run budget and exact identity checks |
| 7.1 | C | Reconstructible raw data and solver metadata | HDF trajectory groups and release manifest |
| 7.2 | C | Immutable raw data; derived data separate | Unique run/release paths; no-overwrite publication |
| 7.3 | C | Split cases before overlapping windows; train-only preprocessing | Family split before paired window selection; no normalization in generator |
| 7.4 | C | Verified high precision; explicit measured conversions | Precision-tagged decimal strings; exact reconstruction and conversion-error reports |
| 7.5 | C | Read-back verified temporary publication | Julia HDF checks and real Python NumPy/h5py checks |
| 7.6 | S | Schema, layout, names, units, types, checksums | Schema v1 documentation and cross-language tests |
| 7.7 | S | Physical state differs from neural input | Velocity diagnostic-only; history/known phase/targets explicit |
| 8.1 | C | All scientific/export/provenance gates before release | Separate software/numerical/dataset acceptance and 32-case coverage |
| 8.2 | S | Report changes, checks actually run, failures, limits | Qualification/release JSON plus human-readable findings |

## Review boundaries

Package internals may intentionally use `muladd` and bounds-elided loops. Shared
SciML error-control code also contains fast-math annotations. Scientific jobs
**must** start with `--math-mode=ieee`, which overrides those declarations;
`require_ieee` rejects a different mode. The CLI mode, an IEEE arithmetic probe,
and the relevant source hashes are qualification evidence. No local numerical
code introduces fast-math annotations. The
qualified arithmetic path and those implementation choices must be documented;
we do not patch or replace them. Type support is not evidence of unrestricted
attainable precision. In particular, the IRK coefficient table contains finite
decimal approximations. The relevant released source and actual analytic/
refinement results, not a method-order label, establish the allowed use.

Numerical agreement is empirical; none of the tolerances is a rigorous global
error bound. Dataset acceptance requires every planned case to contribute a
complete paired history/forecast window. A functioning program can legitimately
produce an incomplete or failed dataset report.
