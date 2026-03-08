#!/usr/bin/env sh

. /dolfinx-env/bin/activate

for i in 1 2 3 4
do
    python3 -u -c "import tests.test_flow_cell as t; t.test_unstructured(k=${i})" > ./test-results-k${i}.txt 2>&1
done
