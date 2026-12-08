# allocation_trainer

Router code; see [docs/ROUTERS.md](../docs/ROUTERS.md).

| File | Purpose |
| --- | --- |
| `router.py` | `tts-router`: download, verify, export, train and predict; bundle loading and the decision rule |
| `router_train.py` | Training for classifier and generative routers |
| `router_data.py` | Turns rollouts or a comparison report into ranking data |
| `oracle.py` | Deployment profiles: objectives, budgets, constraints and oracle labels |
| `workflow.py` | `tts-router-workflow`: plan, collect, export, train and evaluate |
