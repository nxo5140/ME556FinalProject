function Train_robot()
% This program trains the neural-network controller with a genetic algorithm (GA). 
% Training happens with three hand built mazes made, each candidate network drives a simulated tracked robot through those
% mazes, and how well it drives becomes its fitness score. The robot starts every run with a blank map. Five range sensors fill in the map as it
% drives, an A* planner uses that map to suggest a route, and the neural network turns the sensor readings and waypoints into left and right track speeds. The finished
% controller is saved to a .mat file that the Python test notebook loads. The file contains the main function (settings, mazes, training, saving), then
% the maze making, the simulation of one run and its scoring, the neural network, the A* planner, the genetic algorithm, the plotting, and the robot.

%% Parameters
% This portion of the code sets every parameter used in training and stores them in one structure, cfg, which is passed to every other function.
% The robot and its sensors, for example the wheel radius, track spacing, circular footprint, 
% top track speed, control step, the time limit per run (1000 steps, or 150 s), how close counts 
% as reaching the goal, and the five sensors. The map cell size and the A* planner settings of how often it may replan, how far obstacles are grown, the
% extra cost for driving next to an obstacle, and how far ahead the near and far waypoints are on the route.
% The network size: 10 inputs, 12 hidden neurons, and 2 outputs. The turnaround settings add short extra runs that start facing a wall in order for the network to learn to turn around.
% The reward settings define the fitness score, and the last block sets the GA setting for population size, number of generations, elites, tournament size,
% crossover and mutation rates, the shrinking mutation size, the limit on weight values,
% random immigrants, and the random number seed.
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

%% Output settings
% This controls what the trainer shows and saves, how often it simulates, whether to plot the final
% controller, and the output file name. The file name includes the GA seed, so runs with
% different seeds do not overwrite each other.
cfg.revision=mfilename;     
cfg.showTraining=true;
cfg.showPlots=true;
cfg.displayEvery=5;
cfg.animationFrames=20;
cfg.outputFile=sprintf('trained_robot_seed%d.mat', cfg.gaSeed);


%% Compile mazes
% This builds the three training mazes and the list of training runs
% Each maze is turned into a map of logs and rocks by buildTrack,
% then makeScenarios creates three runs per maze. one full run from start to goal and two
% short turnaround runs. Every candidate is scored on all nine.
mazes={trainingMaze(),trainingMazeB(),trainingMazeC()};
envs=cell(size(mazes)); scenarios={};
for m=1:numel(mazes)
    [envs{m},cfg]=buildTrack(mazes{m},cfg);
    scenarios=[scenarios makeScenarios(envs{m},cfg,mazes{m}.turnaroundCell)];
end
env=envs{1};

%% Training
% This creates the starting population and runs the genetic
% algorithm. The random number generator is seeded first, so the same seed always gives the same result.
%  Most of the 50 starting networks get small random weights. The first  is a hand-designed path follower that simply drives toward the
% next waypoint, and the second is a slightly perturbed copy of it. runGeneticAlgorithm then returns the 
% best controller found and the fitness history.
rng(cfg.gaSeed,'twister');
population=0.15*randn(cfg.populationSize,cfg.nParameters);
seed=pathFollowingSeed(cfg);
population(1,:)=seed;
population(2,:)=seed+0.05*randn(1,cfg.nParameters);
[controller,gaHistory]=runGeneticAlgorithm(population,env,cfg,scenarios);

%% Evaluate, report and save
% This portion of the code re-runs the chosen controller on all nine training runs, saves the results and reports them. 
% The saved .mat file holds the controller, the full configuration, the fitness history, the mazes and the recorded runs. A short table of each run's
% outcome, time, progress and fitness is printed, and the final controller's runs are plotted.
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

%% Training mazes
% These define the three training mazes. This makes it easy to design mazes with a main route, loops, dead ends, or whatever may be desired. 
% Each maze also names the cell where the turnaround runs start and which walls get a rock placed against them.
%
% Maze A has a dead end straight ahead with routes around it above and below. Maze B has a longer dead end that stops 
% just short of the goal. Maze C has a corridor toward the goal that is closed off, so the robot has to find a side gap.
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

% makeScenarios builds the list of training runs for one maze. The first is the main run from the maze's start to its goal with the full time limit. If turnaround training is
% on, two more runs start in the dead-end cell angled 20 degrees to either side with a shorter time limit and half the weight in the fitness. 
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

% buildTrack turns a maze description into an environment the simulator can use. It lists every boundary between neighbouring cells, removes the ones that the maze's
% paths open up, and places a log on each remaining boundary. Rocks are then set against the chosen logs, alternating sides. It also sets the field
% boundaries and map size in cfg, converts the start and goal cells to positions, computes each log's orientation for the sensor and collision checks, and
% computes the true route distance from every cell to the goal, used only for scoring.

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

%% Simulating and scoring a run
% This simulates complete runs and scores them. simulateEpisode drives one
% network through one run, evaluateController combines a network's nine runs into its fitness, and loopSeconds detects spinning in place.
% simulateEpisode runs one network through one scenario and returns a scored record of the run. Every 0.15 s it repeats the same cycle, measure the five ranges, add
% to the map, replan the route with A*, pick the near and far waypoints, let the network pick wheel speeds, move the robot, and stop on collision or reaching the goal.
%
% Every run scores +8 for reaching the goal, -6 for a collision and up to +3 for progress toward the goal. It
% loses up to 2 points for spinning in place and up to 1 point for driving closer than 0.15m to obstacles. Main runs also lose 3 points for timing out and a little for
% elapsed time, and gain up to 1 point for how much of the maze was mapped.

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

% evaluateController scores one network on all nine training runs. the fitness is the weighted average of the scores, where main runs count fully and turnaround runs
% count half. This is what the genetic algorithm uses to rank networks.
function [fit,episodes]=evaluateController(c,cfg,scenarios)
n=numel(scenarios); episodes=cell(1,n); total=0; weights=0;
for s=1:n
    episodes{s}=simulateEpisode(c,scenarios{s}.env,cfg,scenarios{s});
    total=total+scenarios{s}.weight*episodes{s}.fitness;
    weights=weights+scenarios{s}.weight;
end
fit=total/weights;
end

% loopSeconds measures how long the robot spent spinning. It moves an 8s window along the run and counts the time where the robot turned a full circle
% or more while staying within 0.75m of where it begain spinning. an early versions of the controller learned to spin instead of exploring a route, and this lets the fitness
% penalize that.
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

%% Neural network
% This is the learned part of the controller. makeObservation builds the network inputs, neuralController runs the network, makeController unpacks a list
% numbers from the GA into weight matrices, and pathFollowingSeed builds the hand designed starting network. The first five inputs are the sensor ranges
% Then is the direction to the near waypoint, 0.8m along the route, as a sine and cosine, the distance to it, and
% the direction to the far waypoint, 2.0m along the route as a sine and cosine. Directions are given as a sine and cosine rather than an angle, so the input does not
% jump suddenly from +180 to -180 degrees when the waypoint passes behind the robot.
function obs=makeObservation(state,ranges,wn,wf,cfg)
dn=wn-state(1:2); df=wf-state(1:2);
bn=atan2(dn(2),dn(1))-state(3);
bf=atan2(df(2),df(1))-state(3);
obs=[ranges(:)/cfg.sensorRange; 
sin(bn); cos(bn); 
min(norm(dn)/cfg.planner.lookNear,1); 
sin(bf); cos(bf)];
end

% neuralController is the network with one hidden layer of 12 tanh neurons and two tanh outputs, with a top speed of 5 rad/s. The two outputs are the
% right and left track speeds, and they drive the robot.

function wheel=neuralController(c,obs)
wheel=c.speed_max*tanh(c.W2*tanh(c.W1*obs+c.b1)+c.b2);
end

% makeController converts one GA candidate into a usable network, the first-layer and second-layer weights and biases. It also
% adds a description of the network and the robot and planner settings, so the saved controller file can be rebuilt in the Python test exactly the same.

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

% pathFollowingSeed builds a hand designed network that is placed in the first
% generation.
function p=pathFollowingSeed(cfg)
W1=zeros(cfg.nHidden,cfg.nInputs); b1=zeros(cfg.nHidden,1);
W2=zeros(cfg.nOutputs,cfg.nHidden); b2=zeros(cfg.nOutputs,1);
W1(1,7)=2; b1(1)=-1;   
W1(2,6)=2; W1(2,9)=0.5;       
W2(:,1)=0.6; b2(:)=0.45;
W2(:,2)=[1;-1];
p=[W1(:).' b1.' W2(:).' b2.'];
end

%% Route planning (A*)
% This section is the A* route planner. planRoute finds a route on the robot's own map, localReach helps when the robot starts inside an
% obstacle, aStar is the search itself, and selectWaypoints picks the two points on the route that are passed to the network.
% planRoute turns the robot's map into a planning grid and finds a route to the goal. Observed obstacles are grown by one cell to allow for the robot's width, and cells
% right next to an obstacle cost extra, so routes run down the middle of gaps instead of hugging walls. Unknown cells count as free, so the planner tries the
% most direct way and replans as the sensors find new logs. If the robot is already inside a margin, the search starts from the nearest cells it can reach.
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

% localReach finds every cell the robot can reach within a few steps of where it is. planRoute uses
% these cells as alternative starting points when the robot's own cell is inside a margin.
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

% traceBack rebuilds the short path from the robot's cell to a reachable cells.
function p=traceBack(parent,id)
p=id;
while parent(p(1))~=0
    p=[parent(p(1)); p]; 
end
end

% aStar is the A* search over the planning grid.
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

% selectWaypoints turns the planned route into the two targets. It finds the route cell closest to the robot, measures distance along the
% route from there, and picks the points 0.8m and 2.0m ahead using pickAt. If there is no route, both waypoints are the actual goal. cellCenter converts cell
% numbers to positions.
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

%% Genetic algorithm
% This section is the genetic algorithm that trains the network. The GA never uses gradients, it only needs each candidate's fitness score.
% runGeneticAlgorithm runs the training loop for 100 generations. In each generation every candidate is turned into a network and scored on all nine training runs. The
% candidates are ranked, the best and mean fitness are recorded, and the best network seen in any generation is kept as the result.
% The next generation is then built in four steps. The 2 best candidates are copied
% unchanged. Most of the rest come from pairs of parents chosen by tournament with probability their weights are mixed by swapping each one at random, and then about 10% of each child's weights get a small random change. The size of those changes shrinks over training from 0.25 to 0.03, so
% early generations explore widely and later ones fine tune. Finally, 2 random candidate are added to keep some variety.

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

%% Plotting
% lightFigure opens a named figure window with a white background.
function fig=lightFigure(name)
fig=figure('Name',name,'NumberTitle','off','Color','w');
end

% showTrainingReplay updates the live training display every few generations. It marks where each candidate's main run ended and how, draws the
% best candidate turnaround runs, and animates its main run with the near and far waypoints. It plots the best and mean fitness over the generations and the
%  current population's scores.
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

% plotSelected shows the final controller after training. For each maze it draws every
% training runs path and the right and left track commands over time.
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

% drawMap draws a maze logs (via drawLogs), rocks, the start, and the goal with its tolerance circle. drawLogs draws each log as a rotated rectangle.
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

%% Robot, sensor and collision models
% This models the robot map. segmentCollision and collisionClearance check contact with obstacles, stepRobot moves the robot, updateMap
% and measureRays model the sensors and the map, and the remaining helpers help with geometry, the grid and the scoring distance field.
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

% collisionClearance measures the gap between the robot's edge and the nearest edge. It is used for the near-miss penalty and recorded as the runs
% minimum clearance.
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

% stepRobot is the differential-drive model of the tracked machine. The two track speeds
% give a forward speed v = r(uR + uL)/2 and a turn rate w = r(uR - uL)/L, where r is the
% wheel radius and L the track spacing. The robot then follows the exact circular arc
% these produce over one time step, or a straight line when it is not turning. Equal
% track speeds drive straight and opposite speeds pivot the robot in place.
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

% updateMap adds one set of sensor readings to the map, where each cell is unknown (0), free (1), or occupied (-1). Cells along each sensor, up to the point it hit
% something, are marked free, and the cell where it hit is marked occupied. A sensor that reaches its full 5m marks nothing occupied, and the robot's own cell is always free.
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

% measureRays simulates the five sensors. For each ray it finds the distance to the edge, the nearest log and the nearest rock, capped
% at 5m. For logs, each ray is rotated into the log's own frame with logCoordinates, which turns the problem into a simple box intersection with boxEntry and slab. For rocks it
% solves the sensor and circle intersection directly.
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

% gridIndex converts positions to map cell numbers and keeps them inside the grid.
function id=gridIndex(points,cfg)
nx=ceil(diff(cfg.bounds(1:2))/cfg.cellSize);
ny=ceil(diff(cfg.bounds(3:4))/cfg.cellSize);
col=max(1,min(nx,1+floor((points(1,:)-cfg.bounds(1))/cfg.cellSize)));
row=max(1,min(ny,1+floor((points(2,:)-cfg.bounds(3))/cfg.cellSize)));
id=row+(col-1)*ny;
end

% buildRouteField is used for scoring only and is never seen by the robot. It finds the true shortest route distance from every cell to the goal, avoiding obstacles grown by
% the robot's radius, using a breadth-first search outward from the goal. A run's progress is how much this distance dropped from the start to the closest point the
% robot reached.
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

% wrapAngle keeps an angle between -180 and +180 degrees.
function angle=wrapAngle(angle)
angle=mod(angle+pi,2*pi)-pi;
end
