# Lab Working Pattern — Recorded from the Lab GPU Build
Atharva Chourey Lab · Recorded 2026-12-01 at Atharva's instruction ("Record these. These snippets would show the working pattern of our lab" + "use timestamp to show efficiency and speed" + "also the latest graph")

## Evidence (in `evidence/`)
1. `01-130606-build-on-vm-request.jpg` — screenshot, EXIF 13:06:06 PST: Atharva commissions the build on the VM ("build the gpu, train a model and get the result here. When should i expect the whole loop completed?"), Lapis status chip: "Building GPU"
2. `02-131230-status-loop-closed-once.jpg` — screenshot, EXIF 13:12:30 PST: "Status?" answered from live logs — loop already closed once (60 steps, loss 4.29 → 2.34, 30s), longer run in progress at step 400+
3. `03-graphs-optimisation-and-gpu-tracking.jpg` — the interim 6-panel graph set (loss, grad norm, perplexity, GPU process totals, throughput, progress summary), data till 13:15 PST
4. `03b-graphs-interim-400-step.png` — the interim graph file itself (full run at step 400: running loss 1.33, −69%)
5. `04-131701-graphs-delivered.jpg` — screenshot, EXIF 13:17:01 PST: graphs delivered in chat with the plain-language read
6. `05-latest-graph-final-450-step-run.png` — LATEST graph, final verified run: 450 steps, loss 4.29 → 1.29 (−70%), perplexity 72.7 → 3.6, 179,550 kernel launches, 118.6B FLOPs

## Timestamped timeline — efficiency & speed (all PST, 2026-12-01)
| Time | Event |
|---|---|
| 12:51:09 | Opening question: "How much investment do we need to create a gpu from scratch?" |
| 12:51–12:52 | Industry answer given ($15M–$1B for a shipping chip company); Atharva challenges it: "Can we not create something under 300 bucks?" |
| 12:52–13:00 | Reframe: designing a GPU is free, manufacturing silicon is the expensive part. $0 software GPU / ~$60–150 FPGA route defined; Lab writes the software |
| 13:00:48 | Atharva: "I want to build an llm on our own gpu" |
| 13:01 | Scope staged — inference first, training second (the real claim); build kicked off on the VM |
| 13:04 | Sweet spot fixed: train ~2M params on-device, run ~33M int8 for inference |
| 13:06:06 | Atharva (screenshot 01): build it on the VM, result here, when? Estimate given honestly in two parts (v0 today; 2M not today, simulator too slow) |
| ~13:03–13:11 | Quick loop closes: 60 steps, 29.7s, loss 4.29 → 2.32, counters logged |
| 13:11–13:12 | Status check (screenshot 02): answered from the actual log file, not from memory — sample admitted to be char-soup at 60 steps |
| 13:15 | Graphs requested; drawn from the real logs (interim, step 400) |
| 13:16:34 | FINAL verified run complete: 450 steps, 229.5s training, loss 4.2867 → 1.2934 (running 1.2857), sample text generated; final graph drawn |
| 13:17:01 | Screenshot 04: delivery in chat |

**Elapsed: question → verified GPU + trained LLM = 25 min 25 sec (12:51:09 → 13:16:34). Build kickoff → verified result = ~15 min. Training itself = 229.5 sec.**

## The working pattern these snippets show
1. **Challenge the industry number first.** Start from the conventional cost, then let the constraint ($300) force the real decomposition: design vs fabrication, software vs silicon.
2. **Fix the sweet spot before building.** A goal that is impressive *and* feasible (train 2M / infer 33M), with the math shown (FLOPs vs throughput) — smaller is a toy, bigger never finishes.
3. **Build the smallest end-to-end loop first.** v0 (57K params) proves GPU → training → generation closes, before any scaling claim.
4. **Status from logs, never from memory.** Every "Status?" is answered by reading the actual run log and counters at that minute, including admitting the weak sample.
5. **Watch the curve, catch the bugs.** Two backprop bugs (attention head stacking axis; wrong triangle zeroed in score-gradient) were invisible until the loss plateaued — fixed, curve fell cleanly to 1.29.
6. **Graph everything.** Loss, grad norm, perplexity, kernel launches, systolic cycles, MACs/FLOPs, SRAM traffic — optimisation and hardware process tracked together, in one figure.
7. **Deliver verified, in the same chat, with timestamps.** Result, sample, counters and graphs arrive where the question was asked; elapsed time is part of the record.
