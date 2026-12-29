# BackendPlan contract

## Responsibilities and ownership

Problem defines semantics. Schedule selects candidates. Lowering proves the selected candidate is implementable and records the result in BackendPlan. Codegen consumes the plan and actual operands. Runtime binds and launches on the device. The parsed scheduling IR, kernel body and loaded handles have independent lifetimes.

Keep each plan in its [operator family](lowering.md). Simple plans can share a file with lower. Complex instruction backends can use a separate plan.py. Put geometry and storage shared by actual callers in geometry.py, storage.py or files named for the relevant mechanism. Place architecture-specific plans in that architecture's family directory. Avoid a central plans directory or a mandatory common base class.

## Required plan details

For each template check axis-to-grid mapping, thread roles, register and memory layouts, vector width and tails, pipelining and synchronization, temporary storage alignment and lifetime, launch requirements and cluster limits. A single pure function may derive fields from validated inputs. Record which conditions require actual operands, devices or load results and where they are checked. The code generator must never reselect the strategy.

- Mandatory options must be enforced or rejected. Check for unknown keys, enums, types, ranges, and combinations. Performance hints should declare their applicability and fallback values at the definition site. Invalid values must still be rejected. Emit only read-only valid values.
- Prefer frozen data classes, tuples, or immutable values. After validation, do not rewrite critical layout and strategy via nested containers, external aliases, or code generators. Read-only mappings must hold independent snapshots. Mutable objects may be used locally during construction.
- The public constructor and direct binding entry points that receive original arguments should share eligibility checks. Internal plans are delivered only through validated paths. Allow local invariants to be checked in constructors to avoid redundant implementation of full selection. When multiple candidates share a strategy, first determine the actual variant, then let emission and allocation use the same physical result.
- For multi-kernel programs, derive all static constraints first, including padding, reduction, epilogue, buffer capacity and reuse, launch order and dependencies. Reject invalid combinations before building the first kernel. Check only the stages in use. Callers should explicitly skip empty work.

## Validate a plan

Track original fields, validation entry points, planned fields, emission, and allocation read points per file according to [special validation](rules.md#backendplan-validation). Distinguish reproduced defects, maintenance risks, and dynamic conditions.
