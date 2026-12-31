using System;
using System.Collections.Generic;

public static class GridSearch
{
    // 0 为墙，正整数为进入该格的代价。行列用 (x,y) 表示。
    public static List<(int,int)> Find(int[,] grid, (int x,int y) start, (int x,int y) goal)
    {
        if (grid == null) throw new ArgumentNullException(nameof(grid));
        bool Passable((int x,int y) p) =>
            p.x >= 0 && p.y >= 0 && p.x < grid.GetLength(1) && p.y < grid.GetLength(0)
            && grid[p.y,p.x] > 0;
        if (!Passable(start) || !Passable(goal)) return new List<(int,int)>();

        int H((int x,int y) p) => Math.Abs(goal.x-p.x)+Math.Abs(goal.y-p.y);
        var open = new List<(int x,int y)> { start };
        var cost = new Dictionary<(int,int),long> { [start] = 0 };
        var prev = new Dictionary<(int,int),(int,int)>();
        var steps = new[] { (1,0), (0,1), (-1,0), (0,-1) };
        while (open.Count > 0)
        {
            int best = 0;
            for (int i = 1; i < open.Count; i++)
                if (cost[open[i]]+H(open[i]) < cost[open[best]]+H(open[best])) best = i;
            var p = open[best];
            open.RemoveAt(best);
            if (p == goal)
            {
                var path = new List<(int,int)> { p };
                while (p != start) { p = prev[p]; path.Add(p); }
                path.Reverse();
                return path;
            }
            foreach (var (dx,dy) in steps)
            {
                int x = p.x+dx, y = p.y+dy;
                if (!Passable((x,y))) continue;
                long g = cost[p] + grid[y,x];
                var next = (x,y);
                if (cost.TryGetValue(next,out long old) && old <= g) continue;
                cost[next] = g;
                prev[next] = p;
                if (!open.Contains(next)) open.Add(next);
            }
        }
        return new List<(int,int)>();
    }
}
