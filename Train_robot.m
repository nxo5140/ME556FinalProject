function Train_robot()

%% Parameters
cfg.wheelRadius=0.15;      
cfg.trackWidth=0.70;        
cfg.robotRadius=0.38;       
cfg.speedmax=5.0;     
cfg.dt=0.15;            
cfg.maxSteps=1000;     
cfg.goalTolerance=0.45;  
cfg.sensorAngles=[90 45 0 -45 -90]*pi/180;
cfg.sensorRange=5.0;       
cfg.cellSize=0.40;         
cfg.planner.minReplanSteps=2;
cfg.planner.inflateCells=1;
cfg.planner.searchRadius=3;
cfg.planner.proximityCost=2;   
cfg.planner.lookNear=0.8;   
cfg.planner.lookFar=2.0;    
cfg.nInputs=10; 
cfg.nHidden=12; 
cfg.nOutputs=2;
cfg.nParameters=cfg.nHidden*cfg.nInputs+cfg.nHidden+ cfg.nOutputs*cfg.nHidden+cfg.nOutputs;
cfg.turnaround.enabled=true;
cfg.turnaround.headingsDeg=[20 -20]; 
cfg.turnaround.maxSteps=160;         
cfg.turnaround.weight=0.5;          
cfg.reward.goal=8;
cfg.reward.collision=6;
cfg.reward.timeout=3;        
cfg.reward.progress=3;  
cfg.reward.discovery=1;     
cfg.reward.time=0.10;       
cfg.reward.loopPerSecond=0.04;
cfg.reward.loopMax=2;
cfg.reward.nearMiss=1.0;    
cfg.nearMiss.margin=0.15;   
cfg.nearMiss.scale=0.10;     
cfg.loop.windowSeconds=8;
cfg.loop.minTurn=2*pi;
cfg.loop.radius=0.75;

cfg.populationSize=50;
cfg.maxGenerations=100;
cfg.eliteCount=2;
cfg.tournamentSize=3;
cfg.crossoverRate=0.85;
cfg.mutationRate=0.10;
cfg.mutationSigmaStart=0.25;
cfg.mutationSigmaEnd=0.03;
cfg.parameterLimit=6;
cfg.immigrantCount=2;
cfg.immigrantSigma=1.0;
cfg.gaSeed=3;

%% output
cfg.revision=mfilename;     
cfg.showTraining=true;
cfg.showPlots=true;
cfg.displayEvery=5;
cfg.animationFrames=20;
cfg.outputFile=sprintf('trained_robot_seed%d.mat', cfg.gaSeed);


%% compiel mazes
mazes={trainingMaze(),trainingMazeB(),trainingMazeC()};
envs=cell(size(mazes)); scenarios={};
for m=1:numel(mazes)
    [envs{m},cfg]=buildTrack(mazes{m},cfg);
    scenarios=[scenarios makeScenarios(envs{m},cfg,mazes{m}.turnaroundCell)];
end
env=envs{1};

%% Training
rng(cfg.gaSeed,'twister');
population=0.15*randn(cfg.populationSize,cfg.nParameters);
seed=pathFollowingSeed(cfg);
population(1,:)=seed;
population(2,:)=seed+0.05*randn(1,cfg.nParameters);
[controller,gaHistory]=runGeneticAlgorithm(population,env,cfg,scenarios);

%% Evaluate, report and save
[fit,episodes]=evaluateController(controller,cfg,scenarios);
isMain=cellfun(@(s) s.fullRun,scenarios);
trainingEpisode=episodes{1};        
mainEpisodes=episodes(isMain);
turnaroundEpisodes=episodes(~isMain);
save(cfg.outputFile,'controller','cfg','gaHistory','env','envs', 'trainingEpisode','mainEpisodes','turnaroundEpisodes','-v7');

fprintf('\nSelected controller | weighted fitness %.3f\n',fit);
for s=1:numel(scenarios)
    e=episodes{s};
    fprintf('  %-26s %-9s %6.1f s | progress %3.0f%% | fitness %6.2f\n', scenarios{s}.name,e.outcome,e.time,100*e.progress,e.fitness);
end
fprintf('Saved %s (trained by %s)\n',cfg.outputFile,cfg.revision);
if cfg.showPlots, plotSelected(episodes,cfg,scenarios); end
end

%% Mazes
function t=trainingMaze()
t.name='Training maze A';
t.size=[6 5]; t.start=[1 3]; t.goal=[6 3]; t.heading=0;
t.turnaroundCell=[4 3];               
t.paths={[1 3;2 3], [2 3;2 4;2 5;3 5;4 5;4 4;5 4;5 3], ...   
    [2 3;2 2;3 2;3 1;4 1;5 1;5 2;5 3], [5 3;6 3], [2 3;3 3;4 3], ...     
    [5 4;6 4;6 5;5 5], [2 4;1 4;1 5], [3 5;3 4], [2 2;1 2;1 1;2 1], [5 2;6 2;6 1], [4 1;4 2]};
t.rocks=[2 4 7 10 14 18];
end

function t=trainingMazeB()

t.name='Training maze B';
t.size=[6 5]; t.start=[1 3]; t.goal=[6 3]; t.heading=0;
t.turnaroundCell=[5 3];           
t.paths={[1 3;2 3], [2 3;3 3;4 3;5 3], ...                     
    [2 3;2 2;2 1;3 1;4 1;4 2;5 2;6 2;6 3], [2 3;2 4;3 4;3 5;4 5;5 5;6 5;6 4;6 3], ...  
    [2 4;2 5;1 5;1 4], [3 4;4 4;5 4], [2 2;1 2;1 1], [3 1;3 2], [5 2;5 1;6 1]};
t.rocks=[3 6 9 12 15 18];
end

function t=trainingMazeC()
t.name='Training maze C';
t.size=[6 5]; t.start=[1 4]; t.goal=[6 4]; t.heading=0;
t.turnaroundCell=[5 4];                     
t.paths={[1 4;2 4;3 4;4 4;5 4], [4 4;4 3;4 2;5 2;6 2;6 3;6 4], ...      
    [2 4;2 5;3 5;4 5;5 5], [2 5;1 5], [6 4;6 5], [4 3;3 3;2 3;1 3], ...
    [2 3;2 2;1 2;1 1;2 1;3 1;4 1], [3 1;3 2], [5 2;5 3], [5 2;5 1;6 1]};
t.rocks=[2 5 9 13 16 19];
end

function sc=makeScenarios(env,cfg,taCell)
sc={struct('name',[env.name ' | main'],'env',env,'start',env.start(:), 'heading',env.heading,'maxSteps',cfg.maxSteps,'fullRun',true,'weight',1)};
if cfg.turnaround.enabled
    p=env.pitch*(taCell(:)-0.5);
    for h=cfg.turnaround.headingsDeg
        sc{end+1}=struct('name',sprintf('%s | turn %+d',env.name,h),'env',env, 'start',p,'heading',h*pi/180,'maxSteps',cfg.turnaround.maxSteps, 'fullRun',false,'weight',cfg.turnaround.weight); 
    end
end
for i=1:numel(sc)
    sc{i}.startRoute=env.routeDistance(gridIndex(sc{i}.start,cfg));
end
end

function [env,cfg]=buildTrack(t,cfg)
pitch=2; thickness=0.30; nx=t.size(1); ny=t.size(2);
cfg.bounds=[0 nx*pitch 0 ny*pitch];
cfg.gridSize=[ceil(diff(cfg.bounds(3:4))/cfg.cellSize), ceil(diff(cfg.bounds(1:2))/cfg.cellSize)];
id=@(xy) xy(:,1)+(xy(:,2)-1)*nx;
allEdges=zeros(0,2);
for row=1:ny
    for col=1:nx
        u=id([col row]);
        if col<nx, allEdges(end+1,:)=[u u+1]; end 
        if row<ny, allEdges(end+1,:)=[u u+nx]; end 
    end
end
open=zeros(0,2);
for i=1:numel(t.paths)
    p=t.paths{i};
    chain=id(p);
    open=[open; sort([chain(1:end-1) chain(2:end)],2)];
end
walls=setdiff(allEdges,open,'rows');
x=pitch*(mod(walls(:,1)-1,nx)+0.5);
y=pitch*(floor((walls(:,1)-1)/nx)+0.5);
vertical=walls(:,2)-walls(:,1)==1;
env.logs=[x+vertical*pitch/2, y+(~vertical)*pitch/2, pitch*ones(size(x)), thickness*ones(size(x)), double(vertical)*pi/2];
rocks=t.rocks(t.rocks<=size(env.logs,1));
w=env.logs(rocks,:);
normal=[-sin(w(:,5)),cos(w(:,5))];
signs=(-1).^(1:numel(rocks)).';
env.rocks=[w(:,1:2)+0.12*signs.*normal,0.22*ones(numel(rocks),1)];
env.name=t.name;
env.pitch=pitch;
env.start=pitch*(t.start(:)-0.5);
env.goal=pitch*(t.goal(:)-0.5);
env.heading=t.heading;
env.cosLog=cos(env.logs(:,5)).'; env.sinLog=sin(env.logs(:,5)).';
env.halfL=env.logs(:,3).'/2;     env.halfW=env.logs(:,4).'/2;
env.routeDistance=buildRouteField(env,cfg);
startCell=gridIndex(env.start,cfg);
end

%% Sim run
function e=simulateEpisode(c,env,cfg,sc)
P=cfg.planner; n=sc.maxSteps;
state=[sc.start(:);sc.heading];
map=zeros(cfg.gridSize,'int8');
hist=zeros(n+1,3); hist(1,:)=state.';
wheels=zeros(n,2); nearXY=nan(n,2); farXY=nan(n,2); turn=zeros(n,1);
path=[]; lastPlan=-inf; lastCell=0; pending=true; seen0=0;
bestRoute=sc.startRoute; success=false; collided=false;
shortfall=0; minClearance=inf;
for k=1:n
    ranges=measureRays(state,env,cfg);
    updated=updateMap(state,ranges,map,cfg);
    if k==1, seen0=nnz(updated); end
    here=gridIndex(state(1:2),cfg);
    pending=pending || here~=lastCell || ~isequal(updated,map);
    map=updated; lastCell=here;
    if (pending || isempty(path)) && k-lastPlan>=P.minReplanSteps
        path=planRoute(map,state,env,cfg); lastPlan=k; pending=false;
    end
    [wn,wf]=selectWaypoints(path,state,env,cfg);
    obs=makeObservation(state,ranges,wn,wf,cfg);
    wheel=neuralController(c,obs);
    previous=state;
    state=stepRobot(state,wheel,cfg);
    wheels(k,:)=wheel.'; nearXY(k,:)=wn.'; farXY(k,:)=wf.';
    turn(k)=cfg.wheelRadius*(wheel(1)-wheel(2))/cfg.trackWidth*cfg.dt;
    hist(k+1,:)=state.';
    collided=segmentCollision(previous(1:2),state(1:2),env,cfg);
    if collided, break; end
    clr=collisionClearance(state(1:2),env,cfg);
    minClearance=min(minClearance,clr);
    shortfall=shortfall+max(0,cfg.nearMiss.margin-clr)*cfg.dt;
    d=env.routeDistance(gridIndex(state(1:2),cfg));
    if isfinite(d), bestRoute=min(bestRoute,d); end
    if norm(state(1:2)-env.goal(:))<=cfg.goalTolerance
        success=true; bestRoute=0; break
    end
end

if ~collided
    map=updateMap(state,measureRays(state,env,cfg),map,cfg); 
end
mapped=(nnz(map)-seen0)/max(1,numel(map)-seen0);
progress=max(0,min(1,(sc.startRoute-bestRoute)/max(sc.startRoute,eps)));
loopSec=loopSeconds(hist(1:k+1,1:2),turn(1:k),cfg);
timedOut=~success && ~collided; w=cfg.reward;
parts.nearMiss=-w.nearMiss*min(1,shortfall/cfg.nearMiss.scale);
parts.goal=w.goal*success;
parts.collision=-w.collision*collided;
parts.progress=w.progress*progress;
parts.loop=-min(w.loopMax,w.loopPerSecond*loopSec);

if sc.fullRun
    parts.timeout=-w.timeout*timedOut;
    parts.discovery=w.discovery*mapped;
    parts.time=-w.time*k/sc.maxSteps;
end

if success 
    e.outcome='goal'; 
elseif collided
    e.outcome='collision'; 
else
    e.outcome='timeout'; 
end

e.name=sc.name; e.track=env.name; e.fullRun=sc.fullRun;
e.nearMissShortfall=shortfall; e.minClearance=minClearance;
e.success=success; e.collided=collided;
e.steps=k; e.time=k*cfg.dt; e.progress=progress; e.mappedFraction=mapped;
e.loopSeconds=loopSec; e.stateHistory=hist(1:k+1,:);
e.wheelHistory=wheels(1:k,:); e.nearXY=nearXY(1:k,:); e.farXY=farXY(1:k,:);
e.pivotSteps=nnz(prod(e.wheelHistory,2)<0);
e.sensorMap=map; e.fitnessParts=parts;
e.fitness=sum(cell2mat(struct2cell(parts)));
end

function [fit,episodes]=evaluateController(c,cfg,scenarios)
n=numel(scenarios); episodes=cell(1,n); total=0; weights=0;
for s=1:n
    episodes{s}=simulateEpisode(c,scenarios{s}.env,cfg,scenarios{s});
    total=total+scenarios{s}.weight*episodes{s}.fitness;
    weights=weights+scenarios{s}.weight;
end
fit=total/weights;
end

function s=loopSeconds(xy,turn,cfg)
n=max(1,round(cfg.loop.windowSeconds/cfg.dt)); s=0;
if numel(turn)<n 
    return; 
end
c=[0;cumsum(turn)]; k=(n:numel(turn)).';
net=abs(c(k+1)-c(k+1-n));
moved=hypot(xy(k+1,1)-xy(k+1-n,1),xy(k+1,2)-xy(k+1-n,2));
s=nnz(net>=cfg.loop.minTurn & moved<cfg.loop.radius)*cfg.dt;
end

%% NN
function obs=makeObservation(state,ranges,wn,wf,cfg)
dn=wn-state(1:2); df=wf-state(1:2);
bn=atan2(dn(2),dn(1))-state(3);
bf=atan2(df(2),df(1))-state(3);
obs=[ranges(:)/cfg.sensorRange; 
sin(bn); cos(bn); 
min(norm(dn)/cfg.planner.lookNear,1); 
sin(bf); cos(bf)];
end

function wheel=neuralController(c,obs)
wheel=c.speed_max*tanh(c.W2*tanh(c.W1*obs+c.b1)+c.b2);
end

function c=makeController(p,cfg)
k=0; n=cfg.nHidden*cfg.nInputs;
c.W1=reshape(p(k+1:k+n),cfg.nHidden,cfg.nInputs); k=k+n;
c.b1=reshape(p(k+1:k+cfg.nHidden),[],1); k=k+cfg.nHidden;
n=cfg.nOutputs*cfg.nHidden;
c.W2=reshape(p(k+1:k+n),cfg.nOutputs,cfg.nHidden); k=k+n;
c.b2=reshape(p(k+1:k+cfg.nOutputs),[],1);
c.parameters=p;
c.format_version=4; c.architecture=[cfg.nInputs cfg.nHidden cfg.nOutputs];
c.hidden_activation='tanh'; c.output_activation='tanh';
c.input_names={'ray_plus90','ray_plus45','ray_0','ray_minus45','ray_minus90','sin_near_bearing','cos_near_bearing','near_distance', 'sin_far_bearing','cos_far_bearing'};
c.output_names={'right_track_rad_s','left_track_rad_s'};
c.sensor_angles_rad=cfg.sensorAngles; c.sensor_range=cfg.sensorRange;
c.speed_max=cfg.speedmax; c.wheel_radius=cfg.wheelRadius;
c.track_width=cfg.trackWidth; c.robot_radius=cfg.robotRadius;
c.grid_cell_size=cfg.cellSize; c.planner=cfg.planner;
c.near_miss=cfg.nearMiss;
c.normalization=['ranges/sensor_range; bearing=atan2(waypoint-robot)-heading encoded [sin;cos]; near distance/look_near capped at 1'];
c.conventions='x right, y up, heading CCW rad, bearing positive left, outputs right then left';
c.trainer=cfg.revision;
end

function p=pathFollowingSeed(cfg)
W1=zeros(cfg.nHidden,cfg.nInputs); b1=zeros(cfg.nHidden,1);
W2=zeros(cfg.nOutputs,cfg.nHidden); b2=zeros(cfg.nOutputs,1);
W1(1,7)=2; b1(1)=-1;   
W1(2,6)=2; W1(2,9)=0.5;       
W2(:,1)=0.6; b2(:)=0.45;
W2(:,2)=[1;-1];
p=[W1(:).' b1.' W2(:).' b2.'];
end

%% A*
function path=planRoute(map,state,env,cfg)
P=cfg.planner; sz=cfg.gridSize; n=P.inflateCells;
occ=double(map==-1);
free=conv2(occ,ones(2*n+1),'same')==0;
free([1 end],:)=false; free(:,[1 end])=false;
goalCell=gridIndex(env.goal(:),cfg); free(goalCell)=true;
near=conv2(occ,ones(2*n+3),'same')>0;
cost=1+P.proximityCost*double(near & free);
here=gridIndex(state(1:2),cfg);

path=[];
if free(here)
    path=aStar(free,cost,here,0,goalCell,sz); 
end
if ~isempty(path)
    return; 
end

passable={map==1, map~=-1};
for k=1:2
    [ids,g0,parent]=localReach(passable{k},here,P.searchRadius,sz);
    keep=free(ids);
    if ~any(keep)
        continue;
    end
    path=aStar(free,cost,ids(keep),g0(keep),goalCell,sz);
    if ~isempty(path)
        path=[traceBack(parent,path(1)); path(2:end)];
        return
    end
end
end

function [ids,g0,parent]=localReach(passable,here,rad,sz)
dist=inf(sz); parent=zeros(sz); dist(here)=0;
queue=zeros(numel(dist),1); queue(1)=here; head=1; tail=1;
while head<=tail
    id=queue(head); head=head+1;
    if dist(id)>=rad
        continue; 
    end
    [r,c]=ind2sub(sz,id);
    nb=[id-1 id+1 id-sz(1) id+sz(1)];
    nb=nb([r>1 r<sz(1) c>1 c<sz(2)]);
    for m=nb
        if passable(m) && isinf(dist(m))
            dist(m)=dist(id)+1; parent(m)=id;
            tail=tail+1; queue(tail)=m;
        end
    end
end
ids=find(isfinite(dist)); g0=dist(ids);
end

function p=traceBack(parent,id)
p=id;
while parent(p(1))~=0
    p=[parent(p(1)); p]; 
end
end

function path=aStar(free,cost,starts,g0,goal,sz)
starts=starts(:); g0=g0(:);
[gr,gc]=ind2sub(sz,goal);
[R,C]=ndgrid(1:sz(1),1:sz(2));
h=(abs(R-gr)+abs(C-gc))*(1+1e-3); 
g=inf(sz); f=inf(sz); parent=zeros(sz);
closed=false(sz); isOpen=false(sz); 
g(starts)=g0; f(starts)=g(starts)+h(starts);
isOpen(starts)=true;
path=[];
while true
    openIds=find(isOpen);                       
    if isempty(openIds)
        return; 
    end           
    fo=f(openIds);
    id=openIds(find(fo==min(fo),1));            
    if id==goal
        break; 
    end
    isOpen(id)=false;                         
    closed(id)=true;                     
    [r,c]=ind2sub(sz,id);
    nb=[id-1 id+1 id-sz(1) id+sz(1)];
    nb=nb([r>1 r<sz(1) c>1 c<sz(2)]);
    for m=nb
        if free(m) && ~closed(m) && g(id)+cost(m)<g(m)
            g(m)=g(id)+cost(m); f(m)=g(m)+h(m); parent(m)=id;
            isOpen(m)=true;                    
        end
    end
end
path=goal;              
while parent(path(end))~=0
    path(end+1,1)=parent(path(end));
end
path=flipud(path);
end

function [wn,wf]=selectWaypoints(path,state,env,cfg)
goal=env.goal(:);
if isempty(path) 
    wn=goal; 
    wf=goal; 
    return; 
end
pts=cellCenter(path,cfg); pts(:,end)=goal;
pos=state(1:2);
[~,i]=min(sum((pts-pos).^2,1));
pts=[pos pts(:,i:end)];
s=[0 cumsum(hypot(diff(pts(1,:)),diff(pts(2,:))))];
wn=pickAt(pts,s,cfg.planner.lookNear);
wf=pickAt(pts,s,cfg.planner.lookFar);
end

function p=pickAt(pts,s,d)
j=find(s>=d,1); 
if isempty(j) 
    j=numel(s);
end
p=pts(:,j);
end

function xy=cellCenter(ids,cfg)
[row,col]=ind2sub(cfg.gridSize,ids(:).');
xy=[cfg.bounds(1)+(col-0.5)*cfg.cellSize; cfg.bounds(3)+(row-0.5)*cfg.cellSize];
end

%% algorithm
function [best,H]=runGeneticAlgorithm(pop,env,cfg,scenarios)
G=cfg.maxGenerations; N=cfg.populationSize; np=cfg.nParameters; L=cfg.parameterLimit;
H.generation=0:G; H.best=zeros(1,G+1); H.mean=H.best;
bestScore=-inf; fig=[];
if cfg.showTraining, fig=lightFigure('Hybrid planner training');
end
for g=H.generation
    replay=cfg.showTraining && isgraphics(fig) && (mod(g,cfg.displayEvery)==0 || g==G);
    fit=zeros(N,1); runs=cell(N,1);
    for i=1:N
        [fit(i),ep]=evaluateController(makeController(pop(i,:),cfg),cfg,scenarios);
        if replay, runs{i}=ep;
        end
    end
    [sf,order]=sort(fit,'descend');
    H.best(g+1)=sf(1); H.mean(g+1)=mean(fit);
    if sf(1)>bestScore
        bestScore=sf(1); best=makeController(pop(order(1),:),cfg);
    end
    fprintf('Gen %3d | best %7.3f | mean %7.3f\n',g,sf(1),mean(fit));
    if replay, showTrainingReplay(fig,runs,order,fit,H,g,env,cfg); 
    end
    if g==G
        break; 
    end
    next=zeros(size(pop)); next(1:cfg.eliteCount,:)=pop(order(1:cfg.eliteCount),:);
    sigma=cfg.mutationSigmaStart+g/max(1,G-1)*(cfg.mutationSigmaEnd-cfg.mutationSigmaStart);
    last=N-cfg.immigrantCount; w=cfg.eliteCount+1;
    while w<=last
        a=pop(tournamentSelect(fit,cfg.tournamentSize),:);
        b=pop(tournamentSelect(fit,cfg.tournamentSize),:);
        if rand<cfg.crossoverRate
            m=rand(1,np)<0.5; t=a(m); a(m)=b(m); b(m)=t;
        end
        a=a+(rand(1,np)<cfg.mutationRate).*sigma.*randn(1,np);
        b=b+(rand(1,np)<cfg.mutationRate).*sigma.*randn(1,np);
        next(w,:)=max(-L,min(L,a));
        if w+1<=last, next(w+1,:)=max(-L,min(L,b));
        end
        w=w+2;
    end
    next(last+1:end,:)=max(-L,min(L,cfg.immigrantSigma*randn(cfg.immigrantCount,np)));
    pop=next;
end
end

function index=tournamentSelect(fitness,n)
candidates=randperm(numel(fitness),n);
[~,i]=max(fitness(candidates)); index=candidates(i);
end

%% plot
function fig=lightFigure(name)
fig=figure('Name',name,'NumberTitle','off','Color','w');
end

function showTrainingReplay(fig,runs,order,fit,H,g,env,cfg)
figure(fig); clf(fig);
ax=subplot(2,2,[1 3]); drawMap(ax,env,cfg);
N=numel(runs); xy=zeros(N,2); out=cell(N,1);
for i=1:N
    xy(i,:)=runs{i}{1}.stateHistory(end,1:2); out{i}=runs{i}{1}.outcome;
end
mk={'goal',[0.05 0.55 0.10],'o';'collision',[0.85 0.10 0.10],'x';'timeout',[0.85 0.45 0.05],'^'};
h=gobjects(3,1);
for j=1:3
    s=strcmp(out,mk{j,1});
    h(j)=scatter(ax,xy(s,1),xy(s,2),40,mk{j,2},mk{j,3},'LineWidth',1.5);
end
legend(ax,h,{'Goal','Collision','Timeout'},'Location','best','AutoUpdate','off');
best=runs{order(1)};
others='';
for s=1:numel(best)
    e=best{s};
    if ~strcmp(e.track,env.name)
        if e.fullRun, others=[others sprintf(' | %s: %s',e.track,e.outcome)]; end
        continue
    end
    if ~e.fullRun
        plot(ax,e.stateHistory(:,1),e.stateHistory(:,2),'m-','LineWidth',1.3);
    end
end
axF=subplot(2,2,2);
plot(axF,H.generation(1:g+1),H.best(1:g+1),'b-',H.generation(1:g+1),H.mean(1:g+1),'k-','LineWidth',1.2);
grid(axF,'on'); xlabel(axF,'Generation'); ylabel(axF,'Weighted fitness');
legend(axF,{'Best','Mean'},'Location','best'); title(axF,'Training fitness');
axP=subplot(2,2,4);
scatter(axP,1:N,sort(fit,'descend'),18,'filled'); grid(axP,'on');
xlabel(axP,'Controller rank'); ylabel(axP,'Weighted fitness'); title(axP,'Current population');
main=best{1}; th=linspace(0,2*pi,40);
trail=plot(ax,nan,nan,'b-','LineWidth',1.5); body=plot(ax,nan,nan,'b-','LineWidth',1.5);
wpN=plot(ax,nan,nan,'cd','MarkerFaceColor','c'); wpF=plot(ax,nan,nan,'ys','MarkerFaceColor','y');
for f=unique(round(linspace(1,main.steps+1,cfg.animationFrames)))
    if ~isgraphics(fig)
        return; 
    end
    q=main.stateHistory(f,:); w=min(f,main.steps);
    set(trail,'XData',main.stateHistory(1:f,1),'YData',main.stateHistory(1:f,2));
    set(body,'XData',q(1)+cfg.robotRadius*cos(th),'YData',q(2)+cfg.robotRadius*sin(th));
    set(wpN,'XData',main.nearXY(w,1),'YData',main.nearXY(w,2));
    set(wpF,'XData',main.farXY(w,1),'YData',main.farXY(w,2));
    title(ax,sprintf('Gen %d | %s: %s%s',g,env.name,main.outcome,others));
    drawnow;
end
end

function plotSelected(episodes,cfg,scenarios)
names=cellfun(@(s) s.env.name,scenarios,'UniformOutput',false);
[tracks,~,group]=unique(names,'stable');
th=linspace(0,2*pi,40);
for m=1:numel(tracks)
    idx=find(group==m); n=numel(idx);
    lightFigure(['Selected controller | ' tracks{m}]);
    for j=1:n
        s=idx(j); e=episodes{s};
        ax=subplot(2,n,j); drawMap(ax,scenarios{s}.env,cfg);
        plot(ax,e.stateHistory(:,1),e.stateHistory(:,2),'b-','LineWidth',1.5);
        q=e.stateHistory(end,:);
        plot(ax,q(1)+cfg.robotRadius*cos(th),q(2)+cfg.robotRadius*sin(th),'b-');
        plot(ax,e.nearXY(1,1),e.nearXY(1,2),'cd','MarkerFaceColor','c');
        title(ax,sprintf('%s\n%s | %.1f s',scenarios{s}.name,e.outcome,e.time));
        ax=subplot(2,n,n+j); t=(0:e.steps)'*cfg.dt;
        stairs(ax,t,[e.wheelHistory;e.wheelHistory(end,:)],'LineWidth',1.2);
        grid(ax,'on'); xlabel(ax,'Time (s)'); ylabel(ax,'rad/s');
        legend(ax,'Right','Left','Location','best');
        title(ax,'Wheel commands');
    end
end
end

function drawMap(ax,env,cfg)
hold(ax,'on'); axis(ax,'equal'); axis(ax,cfg.bounds); grid(ax,'on');
xlabel(ax,'x (m)'); ylabel(ax,'y (m)');
drawLogs(ax,env.logs);
theta=linspace(0,2*pi,80);
for j=1:size(env.rocks,1)
    r=env.rocks(j,:);
    fill(ax,r(1)+r(3)*cos(theta),r(2)+r(3)*sin(theta),[.48 .50 .52],'EdgeColor',[.27 .28 .29]);
end
plot(ax,env.start(1),env.start(2),'go','MarkerFaceColor','g');
plot(ax,env.goal(1),env.goal(2),'rx','MarkerSize',11,'LineWidth',2);
plot(ax,env.goal(1)+cfg.goalTolerance*cos(theta),env.goal(2)+cfg.goalTolerance*sin(theta),'r:');
end

function drawLogs(ax,logs)
for j=1:size(logs,1)
    g=logs(j,:); local=[-1 -1;1 -1;1 1;-1 1].*[g(3)/2 g(4)/2];
    R=[cos(g(5)) -sin(g(5)); sin(g(5)) cos(g(5))];
    v=local*R.'+g(1:2);
    fill(ax,v(:,1),v(:,2),[0.55 0.32 0.15],'EdgeColor',[0.3 0.16 0.06]);
end
end

%% Sim
function hit=segmentCollision(a,b,env,cfg)
r=cfg.robotRadius; lim=cfg.bounds;
hit=any(min(a,b)<=[lim(1);lim(3)]+r) || any(max(a,b)>=[lim(2);lim(4)]-r);
if hit
    return; 
end
d=b-a;
if ~isempty(env.logs)
    f=linspace(0,1,max(2,ceil(norm(d)/0.05)+1)).';
    P=a.'+f*d.';                           
    px=P(:,1)-env.logs(:,1).'; py=P(:,2)-env.logs(:,2).';
    lx=px.*env.cosLog+py.*env.sinLog;
    ly=py.*env.cosLog-px.*env.sinLog;
    ex=max(abs(lx)-env.halfL,0); ey=max(abs(ly)-env.halfW,0);
    hit=any(ex(:).^2+ey(:).^2<=r^2);
    if hit
        return;
    end
end
if ~isempty(env.rocks)
    offsets=env.rocks(:,1:2)-a.';
    frac=max(0,min(1,(offsets*d)/max(dot(d,d),eps)));
    closest=offsets-frac.*d.';
    hit=any(sum(closest.^2,2)<=(r+env.rocks(:,3)).^2);
end
end

function c=collisionClearance(p,env,cfg)
r=cfg.robotRadius; b=cfg.bounds;
c=min([p(1)-b(1), b(2)-p(1), p(2)-b(3), b(4)-p(2)])-r; 
if ~isempty(env.logs)
    [lx,ly]=logCoordinates(p(1),p(2),env);
    ex=abs(lx)-env.halfL; ey=abs(ly)-env.halfW;
    c=min(c,min(hypot(max(ex,0),max(ey,0))-r));    
end
if ~isempty(env.rocks)
    c=min(c,min(hypot(p(1)-env.rocks(:,1),p(2)-env.rocks(:,2))-env.rocks(:,3))-r);
end
end

function state=stepRobot(state,wheel,cfg)
v=cfg.wheelRadius*(wheel(1)+wheel(2))/2;
omega=cfg.wheelRadius*(wheel(1)-wheel(2))/cfg.trackWidth;
theta=state(3); dtheta=omega*cfg.dt;
if abs(omega)<1e-9
    delta=v*cfg.dt*[cos(theta);sin(theta)];
else
    delta=(v/omega)*[sin(theta+dtheta)-sin(theta); -cos(theta+dtheta)+cos(theta)];
end
state=[state(1:2)+delta; wrapAngle(theta+dtheta)];
end

function map=updateMap(state,ranges,map,cfg)
angles=state(3)+cfg.sensorAngles(:).';
dx=cos(angles); dy=sin(angles);
t=(0:cfg.cellSize/4:cfg.sensorRange).';
x=state(1)+t.*dx; y=state(2)+t.*dy;
inside=t<ranges(:).';
freeCells=gridIndex([x(inside).'; y(inside).'],cfg);
map(freeCells(map(freeCells)==0))=1;
hit=ranges(:).'+1e-8*cfg.cellSize;
hitX=state(1)+hit.*dx; hitY=state(2)+hit.*dy; b=cfg.bounds;
valid=ranges(:).'<cfg.sensorRange-1e-9 & hitX>b(1) & hitX<b(2) & hitY>b(3) & hitY<b(4);
if any(valid)
    map(gridIndex([hitX(valid);hitY(valid)],cfg))=-1; 
end
map(gridIndex(state(1:2),cfg))=1;
end

function ranges=measureRays(state,env,cfg)
angles=state(3)+cfg.sensorAngles(:); dx=cos(angles); dy=sin(angles);
b=cfg.bounds; x=state(1); y=state(2);
tx=inf(size(dx)); ty=inf(size(dy));
pos=dx>1e-12; neg=dx<-1e-12;
tx(pos)=(b(2)-x)./dx(pos); tx(neg)=(b(1)-x)./dx(neg);
pos=dy>1e-12; neg=dy<-1e-12;
ty(pos)=(b(4)-y)./dy(pos); ty(neg)=(b(3)-y)./dy(neg);
ranges=min(cfg.sensorRange,min(tx,ty));
if ~isempty(env.logs)
    [ox,oy]=logCoordinates(x,y,env);
    lx=dx.*env.cosLog+dy.*env.sinLog; ly=dy.*env.cosLog-dx.*env.sinLog;
    ranges=min(ranges,min(boxEntry(ox,oy,lx,ly,env.halfL,env.halfW),[],2));
end
if ~isempty(env.rocks)
    rx=env.rocks(:,1).'-x; ry=env.rocks(:,2).'-y;
    along=dx.*rx+dy.*ry; perp=dy.*rx-dx.*ry;
    disc=env.rocks(:,3).'.^2-perp.^2;
    rr=along-sqrt(max(0,disc)); rr(disc<0 | rr<0)=inf;
    ranges=min(ranges,min(rr,[],2));
end
end

function [lx,ly]=logCoordinates(x,y,env)
px=x-env.logs(:,1).'; py=y-env.logs(:,2).';
lx=px.*env.cosLog+py.*env.sinLog; ly=py.*env.cosLog-px.*env.sinLog;
end

function t=boxEntry(x,y,dx,dy,hx,hy)
[nearX,farX]=slab(x,dx,hx); [nearY,farY]=slab(y,dy,hy);
t=max(0,max(nearX,nearY)); t(t>min(farX,farY))=inf;
end

function [near,far]=slab(origin,direction,halfSize)
parallel=abs(direction)<1e-12; direction(parallel)=1;
a=(-halfSize-origin)./direction; b=(halfSize-origin)./direction;
near=min(a,b); far=max(a,b);
near(parallel)=-inf; far(parallel)=inf;
outside=parallel & abs(origin)>halfSize;
near(outside)=inf; far(outside)=-inf;
end

function id=gridIndex(points,cfg)
nx=ceil(diff(cfg.bounds(1:2))/cfg.cellSize);
ny=ceil(diff(cfg.bounds(3:4))/cfg.cellSize);
col=max(1,min(nx,1+floor((points(1,:)-cfg.bounds(1))/cfg.cellSize)));
row=max(1,min(ny,1+floor((points(2,:)-cfg.bounds(3))/cfg.cellSize)));
id=row+(col-1)*ny;
end

function field=buildRouteField(env,cfg)
h=cfg.cellSize; b=cfg.bounds;
nx=ceil(diff(b(1:2))/h); ny=ceil(diff(b(3:4))/h);
[X,Y]=meshgrid(b(1)+((1:nx)-0.5)*h,b(3)+((1:ny)-0.5)*h);
r=cfg.robotRadius+h/2;
blocked=X<=b(1)+r | X>=b(2)-r | Y<=b(3)+r | Y>=b(4)-r;
for j=1:size(env.logs,1)
    w=env.logs(j,:);
    lx=(X-w(1))*cos(w(5))+(Y-w(2))*sin(w(5));
    ly=(Y-w(2))*cos(w(5))-(X-w(1))*sin(w(5));
    blocked=blocked | (abs(lx)<=w(3)/2+r & abs(ly)<=w(4)/2+r);
end
for j=1:size(env.rocks,1)
    k=env.rocks(j,:);
    blocked=blocked | hypot(X-k(1),Y-k(2))<=k(3)+r;
end
target=gridIndex(env.goal(:),cfg);
field=inf(ny,nx);
if blocked(target), return; end
field(target)=0;
queue=zeros(numel(field),1); queue(1)=target; head=1; tail=1;
while head<=tail
    id=queue(head); head=head+1; [row,col]=ind2sub([ny nx],id);
    nb=[id-1 id+1 id-ny id+ny];
    nb=nb([row>1 row<ny col>1 col<nx]);
    for nxt=nb
        if ~blocked(nxt) && isinf(field(nxt))
            tail=tail+1; queue(tail)=nxt; field(nxt)=field(id)+h;
        end
    end
end
end

function angle=wrapAngle(angle)
angle=mod(angle+pi,2*pi)-pi;
end