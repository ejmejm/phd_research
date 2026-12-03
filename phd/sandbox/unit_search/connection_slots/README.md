# Connection slots

[Output prioritization](../output_prioritization/README.md) chose a parent for each new hidden unit. Connection search still tracked every possible input. Here, candidate connections must fit in the same budget as established connections.

## Can a unit find useful inputs with fewer candidate slots?

Each candidate costs a slot, so testing every input leaves room for fewer hidden units.
With half-size pools, replacing weak candidates reduced RMSE from 0.425 to 0.349. Testing all inputs reached 0.351.
[Search within a connection budget](1_budgeted_search.ipynb)

## Is connection search enough if the hidden units stay fixed?

In output prioritization, the network chose where to put a new unit. Here, the parent can spend its own capacity on a child.
At the first target change, one parent keeps its children. The other can replace them. Both can still search for inputs. Replacement reduced mean RMSE from 0.866 to 0.809 after the first change.
[Child replacement experiment](2_child_search.ipynb)

## Can one rule test both a new connection and a new hidden unit?

A child contributes through its link to the parent. Test that link with the same rule as a link to a raw input. The shared test reached 0.801 mean RMSE after the first change. Separate tests reached 0.810.
[Shared test experiment](3_parent_search.ipynb)

Each experiment uses 30 paired seeds. The first reports mean RMSE over the final 4,000 examples.
The other two report mean RMSE over all 190,000 examples after the first change.
The implementation uses dense arrays with masks. These results measure the connection budget. Runtime and memory scaling remain open.

[Earlier experiments and method notes](old/progression_notes.md)
