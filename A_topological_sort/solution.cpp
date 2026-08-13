#include <functional>
#include <iostream>
#include <queue>
#include <vector>

using namespace std;

vector<int> make_order(const vector<vector<int>>& next_ops, vector<int> deps_left) {
    priority_queue<int, vector<int>, greater<int>> ready;

    for (int op = 1; op < static_cast<int>(deps_left.size()); ++op) {
        if (deps_left[op] == 0) {
            ready.push(op);
        }
    }

    vector<int> order;
    order.reserve(deps_left.size() - 1);

    while (!ready.empty()) {
        int op = ready.top();
        ready.pop();
        order.push_back(op);

        // Эта операция может разблокировать несколько следующих.
        for (int next_op : next_ops[op]) {
            --deps_left[next_op];
            if (deps_left[next_op] == 0) {
                ready.push(next_op);
            }
        }
    }

    return order;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n, m;
    cin >> n >> m;

    vector<vector<int>> next_ops(n + 1);
    vector<int> deps_left(n + 1, 0);

    for (int i = 0; i < m; ++i) {
        int from, to;
        cin >> from >> to;
        next_ops[from].push_back(to);
        ++deps_left[to];
    }

    vector<int> order = make_order(next_ops, deps_left);

    if (static_cast<int>(order.size()) != n) {
        cout << "IMPOSSIBLE\n";
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        if (i > 0) {
            cout << ' ';
        }
        cout << order[i];
    }
    cout << '\n';

    return 0;
}
