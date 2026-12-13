# Two-minute demo

No API key, no network, no private dataset.

    python3 demo/run_demo.py

It builds a small synthetic dataset in a temporary directory and prints:

1. the request: budget, objective, cutoff and the protected limit;
2. the allocation the rules choose, the sentence they write for it, and the
   numbers behind it, including the contribution term each booking is judged on;
3. a proposal that changes two rows at once, refused with the exact reason.

The dataset is `code/demo_dataset.py`, which the tests build from as well. Every
figure in it is invented: two contribution terms, a cap that only takes effect
after the cutoff, one placement that is not eligible, and one booking whose
projection is negative so it is never funded.

What the demo shows about the design: the money is decided by code, the model can
only keep the plan or propose one change with a cited source, and a refusal names
the rule it broke instead of silently dropping the change.
