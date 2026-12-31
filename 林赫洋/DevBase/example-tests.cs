// 纯 C# 验收用例。独立运行，不放入 Unity Assets。
using System;
using System.Collections.Generic;
using System.Linq;
class ExampleTests
{
    static int checks;
    static void Verify(bool b,string name) {
        ++checks;
        if (!b) throw new Exception(name);
    }
    sealed class View : IBagView
    {
        public event Action<int> Clicked;
        public int Calls;
        public void Select(int i) => Clicked?.Invoke(i);
        public void Draw(int i,InventoryModel.Slot s){Calls++;}
    }
    static void Bag(){
        var model=new InventoryModel(6,new Dictionary<int,int>{{1,5},{2,1}});
        model.TryAdd(1,4);model.TryAdd(2,1);
        var v=new View();
        var control=new InventoryController(model,v);
        control.Open();control.Open();
        Verify(v.Calls==6,"Open twice");
        Verify(model.TryAdd(1,3)==0 && model[0].count==5 && model[2].count==2,"4+3");
        Verify(v.Calls==8,"refresh slots");
        control.Close();
        Verify(model.TryAdd(1,2)==0 && v.Calls==8,"unsubscribe");
        control.Open();
        Verify(v.Calls==14 && model[2].count==4,"redraw all");
        v.Select(0);v.Select(1);
        Verify(model[1].count==5&&model[0].id==2,"swap different");
        Verify(!model.Move(1,0,1)&&model[1].count==5,"reject partial swap");
        Verify(model.Move(1,2,5)&&model[1].count==4&&model[2].count==5,"partial merge");
        Verify(model.Remove(2,5)&&model[2].id==0,"empty");
        var before=model.Snapshot();var wrong=model.Snapshot();
        wrong[0]=new InventoryModel.Slot(2,2);
        Verify(!model.Restore(wrong)&&model[0].count==1,"restore is atomic");
        Verify(model.TryAdd(1,100)==79,"return overflow");
        Verify(model.Restore(before)&&model[2].id==0,"restore snapshot");
        var random=new Random(3);
        for(int k=0;k<800;k++){
            int old=model.Snapshot().Sum(z=>z.count);
            int i=random.Next(6),j=random.Next(6),amount=random.Next(1,9);
            switch(k%3){
                case 0: old+=amount-model.TryAdd(random.Next(1,3),amount);break;
                case 1: if(model.Remove(i,amount))old-=amount;break;
                default:model.Move(i,j,amount);break;
            }
            Verify(old==model.Snapshot().Sum(z=>z.count),"conservation");
            Verify(model.Snapshot().All(z=>z.id==0?z.count==0:z.count>0&&z.count<=(z.id==1?5:1)),"stack limit");
        }
    }
    static void FSM(){
        float distance=0;
        var f=new Machine();
        f.Add(Mode.Idle,new IdleState(f));f.Add(Mode.Move,new MoveState(f,dt=>distance+=dt));
        f.Add(Mode.Attack,new AttackState(f));f.Add(Mode.Dead,new DeadState(f));
        f.Change(Mode.Idle);f.Moving=true;f.Tick(.1f);
        Verify(f.Current==Mode.Move&&distance==0,"enter Move");
        f.Tick(.1f);Verify(distance>0,"movement");
        f.AttackPressed=true;f.Tick(0);
        f.Moving=false;
        for(int i=0;i<3;i++){f.AttackPressed=true;f.Tick(.1f);Verify(f.Current==Mode.Attack,"attack has priority");}
        f.Tick(.1f);Verify(f.Current==Mode.Idle,"four 0.1s ticks should finish attack");
        f.Killed=true;f.AttackPressed=true;f.Tick(.1f);f.Change(Mode.Move);
        Verify(f.Current==Mode.Dead,"dead is final");
    }
    // 用独立的反复松弛算法作代价对照。
    static long Cost(int[,] grid){
        int h=grid.GetLength(0),w=grid.GetLength(1);
        var dist=new long[h,w];
        for(int y=0;y<h;y++)for(int x=0;x<w;x++)dist[y,x]=long.MaxValue;
        dist[0,0]=0;
        for(int i=0;i<h*w;i++){
            bool changed=false;
            for(int y=0;y<h;y++)for(int x=0;x<w;x++){
                if(dist[y,x]==long.MaxValue)continue;
                foreach(var (dx,dy) in new[]{(-1,0),(1,0),(0,-1),(0,1)}){
                    int a=x+dx,b=y+dy;
                    if(a<0||a>=w||b<0||b>=h||grid[b,a]<=0)continue;
                    if(dist[y,x]+grid[b,a]<dist[b,a]){dist[b,a]=dist[y,x]+grid[b,a];changed=true;}
                }
            }
            if(!changed)break;
        }
        return dist[h-1,w-1];
    }
    static void Paths(){
        int[,] grid=new int[7,12];
        for(int i=0;i<84;i++)grid[i/12,i%12]=i>=39&&i<45?5:1;
        foreach(int i in new[]{16,28,52,64,21,57,58})grid[i/12,i%12]=0;
        var path=GridSearch.Find(grid,(0,3),(11,3));
        Verify(path.Count==18&&path.Skip(1).Sum(p=>grid[p.Item2,p.Item1])==17,"default map");
        Verify(GridSearch.Find(grid,(4,1),(11,3)).Count==0,"wall start");
        Verify(GridSearch.Find(grid,(-1,0),(1,1)).Count==0,"invalid start");
        Verify(GridSearch.Find(grid,(0,0),(0,0)).Count==1,"already there");
        Verify(GridSearch.Find(new int[,]{{1,0,1}},(0,0),(2,0)).Count==0,"unreachable");
        Verify(GridSearch.Find(new int[,]{{1,int.MaxValue,1},{1,1,1}},(0,0),(2,0)).Count==5,"avoid high cost");
        var r=new Random(94);
        for(int i=0;i<80;i++){
            int h=r.Next(2,8),w=r.Next(2,10);
            grid=new int[h,w];
            for(int y=0;y<h;y++)for(int x=0;x<w;x++)grid[y,x]=r.Next(4)==0?0:r.Next(1,8);
            grid[0,0]=grid[h-1,w-1]=1;
            path=GridSearch.Find(grid,(0,0),(w-1,h-1));
            Verify(Cost(grid)==(path.Count==0?long.MaxValue:path.Skip(1).Sum(p=>(long)grid[p.Item2,p.Item1])),"weighted board "+i);
        }
    }
    static void Main(){Bag();FSM();Paths();Console.WriteLine("Pure C# cases passed, assertions = "+checks);}
}
