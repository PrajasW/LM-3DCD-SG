# CLANKER — lecture transcript

## Welcome

**[00:00] title**

Hello, and welcome. In this lecture I will walk you through CLANKER, a project about robots that come back to a room they have seen before. CLANKER does two things, and it does them without training any neural network. It finds where the robot is in its old map, and it tells which objects have moved since the last visit. This work was done by Ch Shreyash, Farzana S and Prajas Wadekar, at IIIT Hyderabad, as a project for the Mobile Robotics course.

**[00:29] What you will learn**

Here is our plan for today. First, I will set up the problem, so that you know exactly what we are trying to solve. Then some background: scene graphs, rigid transforms, the classic RANSAC recipe, cliques, and ICP. Nothing is assumed; we build it up together. Then the one key idea that the whole method rests on. Then the method itself, step by step, on a real example. Then how to get the objects automatically, with a frozen neural network instead of human labels. Then the experiments. For every result, we will stop and ask: what can we actually conclude from this? And we finish with failures, limitations and a short recap. If a word is new to you, do not worry: each one is explained when we get to it.

## The problem

**[01:16] A robot comes back to a room**

Imagine a home robot. Some time ago it scanned this room and built a 3D map of it. Here you see the map from above. The grey points are the floor and the walls, and each coloured blob is an object: a couch, a desk, a table, a chair. Today the robot comes back and scans the room again. But it has no idea where it is. There is no GPS indoors, and its odometry from the last visit is long gone. So the new scan lives in its own coordinate frame, rotated and shifted by an unknown amount. If we knew the right rigid transform, we could move the new scan onto the old map, like this. And now something interesting shows up. Most objects land right on top of their old selves. But a few do not: they were moved between the two visits. Here, a couch, a table, two chairs and a door, shown in red, are in new places.

**[02:12] Two questions, one chicken-and-egg problem**

So the robot faces two questions. The first is: where am I? We call this relocalization. We want the rigid transform that maps the new scan into the old map, and we have no initial guess. The second question is: what moved? We call this change detection. For every object in the map, we want to know whether it stayed or moved, and if it moved, where it went. Notice how the two questions depend on each other. To find the pose, you would like to use only the objects that did not move. But to know which objects did not move, you would like to know the pose first. It is a chicken-and-egg problem, and the heart of this lecture is how we break it. Why does it matter? A robot that lives in a home for months revisits the same rooms again and again. If it can relocalize and then update only the objects that moved, it can keep one map alive for a long time, instead of rebuilding it from scratch every day.

## Background

**[03:09] From 3D scans to scene graphs**

Let us start with the data. A 3D scan is a large set of points, in our case the vertices of a mesh, captured by a depth camera carried around the room. Our scans come from 3RScan, a dataset of real indoor rooms, each scanned several times over a period of months, so the rooms really did change in between. Raw points are hard to reason about. So we summarise each scan as an object-level scene graph. Every object becomes a node, with its class, like chair or table, its points, its centre and its size. Edges can describe relations between objects, such as standing on, or close by. The 3DSSG dataset provides such graphs for every scan in 3RScan. The big win is size. Our scans have about 48 thousand points on average, but a room becomes only a few dozen objects: an annotated map has about 28 objects on average.

**[04:07] Rigid transforms and how we measure pose error**

Next, rigid transforms. Moving a rigid scan means rotating it and then translating it. Three numbers describe the rotation and three the translation: six degrees of freedom in total. We write the transform as a four by four matrix T, and the set of all such transforms is called SE(3). How do we judge an estimated pose? We compare it with the true one. The rotation error, RRE, is the angle of the rotation that is still left over. The translation error, RTE, is the distance between the estimated and the true translation. A visit counts as relocalized if both errors are small. We use the two standard thresholds of the 3RScan benchmark: 10 cm and 10°, and the looser 20 cm and 20°. If a method returns no pose at all, that also counts as a failure. Some papers also report registration recall, RR: the share of visits whose points end up within 20 cm of their true positions, measured as a root-mean-square error. We report it too, so that our numbers are comparable with theirs.

**[05:17] The classic recipe - features, RANSAC and ICP**

How is relocalization usually solved? The classic recipe is dense registration. First, compute a local descriptor at many points of both scans. A popular choice is FPFH, which summarises the shape of the surface around a point. Then match points with similar descriptors. Here are such matches between two point sets. Many are right, shown in blue, but many are wrong, shown in red. To survive the wrong matches, we use RANSAC. Pick three matches at random, compute the transform they imply, and count how many of the other matches agree with it. Repeat this many times, and keep the transform with the most supporters. That is the whole trick: wrong matches rarely agree with each other, so the largest group of agreeing matches is usually right. TEASER++ is a more recent alternative that finds the agreeing set with a robust, certifiable solver instead of random sampling. Keep this idea of agreement in mind. It comes back in our method. Finally, a rough pose is usually polished with ICP, the iterative closest point algorithm. It pairs every point with its nearest neighbour in the other scan, solves for the best small correction, and repeats until nothing changes. ICP is very precise, but it needs a good starting pose. From a bad start, it gets stuck.

**[06:40] Learning to align scene graphs**

A second family of methods works directly on scene graphs and learns to align them. SGAligner, for example, trains a neural network to describe every object from its points, its relations and its attributes. It matches objects whose descriptions are similar, and then registers the scans using the matched objects. SG-PGM treats the matching as a graph matching problem, also learned. These methods are clever, but notice two things. They need training data. And they are trained and tested on overlapping parts of one single scan, where nothing has moved and the parts are roughly aligned already. A real revisit is different: objects have moved, and the new scan can come in any orientation. We will see in the results what that does to them. Also, both dense registration and the learned aligners give you only a pose. Moved objects are treated as noise to be ignored. Nobody tells you what moved.

**[07:38] One more tool - cliques**

One more tool before the key idea: cliques. A graph is a set of nodes, connected by edges. A clique is a group of nodes in which every node is connected to every other node. The maximum clique is the largest such group. Here, these five nodes form the maximum clique. Pick any two of them, and you will find an edge between them. Finding the maximum clique is hard in general, but our graphs are small enough that an exact search takes only milliseconds. Hold on to this picture. In a minute, the nodes will be object matches, and an edge will mean that two matches agree with each other.

## The key idea

**[08:15] Static objects keep their distances**

Here is the key idea of the whole project. Take two objects in the map, say the desk and the cabinet, and measure the distance between their centres. Now look at the same two objects in the new scan. The scan is rotated and shifted, so every coordinate has changed. But if neither object moved, the distance between them stays the same, up to a few centimetres of measurement noise. Rotations and translations do not change distances. Now take an object that was moved, like the couch. Its distances to the other objects change. So distances let us tell static objects from moved ones, without knowing the pose. That is the invariant: objects that did not move keep their mutual distances, whatever the frame. And it breaks the chicken-and-egg problem. We can find the static objects first, by checking distances, and only then compute the pose from them. There is a bonus. Objects that moved together, say a table carried along with its chairs, also keep their distances to each other. So the same test can find groups that moved together.

## The method

**[09:20] CLANKER at a glance**

Here is the whole method on one slide. We will go through it stage by stage. First, both scans are cut into objects. Either we take the annotation that comes with the dataset, or, as we will see later, we predict the objects with a frozen neural network. Second, each object gets a small description that does not depend on the frame. Third, we propose candidate matches between map objects and visit objects. Fourth, among all candidates, we find the largest set that agrees on distances. That is the static set. Fifth, from the static set we compute the pose, or we decline if the evidence is too weak. And sixth, with the pose in hand, we test the remaining objects to find the ones that moved.

**[10:07] Describing an object without coordinates**

Let us start with the description of an object. We cannot use its coordinates, because those depend on the frame. So we use properties that do not: its class, its size, and how high it sits above the floor. First we find the floor. We fit a plane to the floor points, which gives us the up direction. The height of an object is the height of its centre above that plane. For the size, we measure three extents. The vertical one is measured along the up direction. The two horizontal ones come from the smallest rectangle that fits around the object's footprint. We use the 2nd and 98th percentiles of the points, so that a few stray points do not inflate the box. Why the smallest rectangle, and not the usual principal axes of the points? For a square table, the principal axes are unstable: they can point anywhere. The smallest rectangle is the same in both visits. We also keep a radius, half the diagonal of the box, which says roughly how big the object is. We will need it for tolerances.

**[11:11] Step 1 - candidate matches**

Now, candidate matches. For a map object a and a visit object b of the same class, we compute a cost, kappa. It adds up the differences of the logarithms of the three extents, plus the difference in height, divided by a scale of 30 centimetres. The logarithm makes the size comparison relative. A difference of 10 cm matters a lot for a cup, and very little for a wardrobe. A pair becomes a candidate if its cost is below a threshold, and if it is among the three cheapest options for either of the two objects. Here are the candidates for our example room. Notice the two chairs. Each chair in the map gets a candidate with each chair in the visit, because they look alike. We do not try to decide yet which chair is which. Geometry will decide. In this pair there are 12 candidates. Only 6 of them are correct matches of objects that stayed in place. The other 6 are either wrong, or involve an object that moved. And that is fine: the next step sorts them out.

**[12:13] Step 2 - which matches agree?**

Now the central test. Take two candidates: a matched to b, and a prime matched to b prime. If both matches are correct, and both objects are static, then the distance from a to a prime in the map equals the distance from b to b prime in the visit. Of course measurements are noisy, so we allow a tolerance, tau: 10 cm, plus 10 percent of the sizes of the two objects involved. Big objects get more slack, because when a large object is only partly seen, its centre shifts. We also check that the height difference between the two objects agrees, which the distance alone does not guarantee. And two candidates that reuse the same object can never agree. Now build a graph. Every candidate becomes a node, and we draw an edge between two candidates whenever they pass this test. We call it the compatibility graph.

**[13:07] The static set is a maximum clique**

Here is the compatibility graph of our example. Each dot is one of the 12 candidate matches. I have coloured them with the ground truth, which the method of course does not know. Blue dots are correct matches of static objects. Red dots are wrong, or involve an object that moved. Now let us add the edges. Watch the blue dots: they all become connected to each other, because correct static matches always agree. The red dots connect only here and there, by chance. So we take the maximum clique: the largest set of candidates that all agree with each other. That is our static set, S. In this example it contains exactly the 6 correct static matches, and nothing else. Why is this so robust? For a wrong match to sneak into the static set, it has to agree with every single member, not just with one or two. That is very hard to do by chance. Then we remove the static set, and look for the next largest clique among what is left. These smaller cliques, of at least two matches, are groups that kept their distances to each other but not to the room: candidates for objects that moved together. Here, the couch and a chair form such a group. Keep an eye on it; we will see later that it is a coincidence.

**[14:24] Step 3 - the pose**

With the static set, the pose is easy. We have pairs of centres, one in the map and one in the visit, and we solve for the rotation and translation that align them best, in the least-squares sense. This is the classic Kabsch, or Umeyama, solution, and it has a closed form. Two refinements. Each object gets a weight, so that large objects, whose centres are less certain, count less. And we add the two floor normals as an extra pair of directions, so that the floors are forced to agree. This first pose is already close: in our example, 1.3° and 9 cm from the truth. We then refine it with point-to-plane ICP, using the points of the static objects plus the floor, walls and ceiling, at three scales, from coarse to fine. After ICP, the error is down to half a degree and 1.3 cm. Notice how ICP and the clique work together. The clique gives ICP a good start, and ICP gives the clique's rough answer its precision.

**[15:29] Knowing when to say "I don't know"**

An important design choice: CLANKER is allowed to say, I don't know. It declines to return a pose in three situations. First, if the static set has fewer than three objects. Three points are the minimum to fix a rotation. Second, if the static objects lie nearly on one line. Then the scan could still spin around that line, so the rotation is not determined. Third, if ICP ends with a poor fit, where fewer than 30 percent of the points find a partner. Why decline? Because for a robot, a wrong pose is worse than no pose. With no pose, the robot knows it should look around some more. With a wrong pose, it confidently writes garbage into its map.

**[16:12] Step 4 - which objects moved?**

Now the second task: which objects moved? With the pose, every map object can be placed into the new scan. A static object lands on itself, and a moved one does not. Whenever we propose a motion M for an object, we accept it only if four tests pass. The motion must fit: at least 60 percent of the object's points must land within 5 cm of the new object. It must fit clearly better than not moving at all: the overlap must rise by at least 30 percentage points. It must keep the object upright, with at most 15° of tilt. And it must move the object noticeably, by at least 10 cm on average. Here is the table of our example room. In blue, its points where they were before; in orange, the same points after the proposed motion. Before the motion, almost nothing overlaps the table in the new scan. After it, most points do. Motions are proposed in three stages. First, a recovery pass. Objects outside the static set that already sit in place are labelled static. And every match in the static set is re-checked on its points, which catches objects that were turned or shifted in place. Second, groups. Each leftover clique of at least two objects gets one shared motion, if it passes the tests. Our couch and chair failed them: they had not moved together, so the group was rejected. Third, single objects. Every remaining same-class pair is aligned by ICP, starting from eight different headings, and the Hungarian algorithm picks the cheapest one-to-one assignment. In our example, this finds the couch, the table and both chairs, all matched to the right instances.

**[17:54] The method in one picture**

Let us put it all together. Candidates from frame-free descriptors. The largest set of distance-consistent candidates as the static set. A pose from that set, or an honest refusal. And motions, tested on the points, for everything else. Notice what is not here: no training, no initial guess, and no assumption about the frame. Every step is a few lines of geometry, and the whole relocalization takes about a quarter of a second once the objects are known.

## Objects without annotation

**[18:24] Where do the objects come from?**

Everything so far assumed that someone had already cut each scan into objects. In the dataset, people did that, by hand. A real robot does not have that luxury. So the next question is: can we get the objects automatically, and still relocalize? And we want to do it without training anything ourselves.

**[18:45] Self-supervised 3D encoders**

We use a recent family of self-supervised encoders for 3D point clouds, all built on the Point Transformer V3 architecture. Self-supervised means that they learned from huge amounts of unlabelled 3D data, by teaching the network to agree with itself on different views of the same scene. We try three of them. Sonata, from CVPR 2025. Concerto, from NeurIPS 2025, which also learns from images. And Utonia, from ICML 2026, one encoder for indoor rooms, outdoor scenes and single objects. Their authors also release a small linear layer that turns the features into twenty ScanNet classes, like chair, table or wall. We use all of them exactly as released, frozen. And none of the three papers lists 3RScan among its training data.

**[19:38] From points to object pieces**

Here is what happens on a real scan. The encoder gives every point a feature vector and a class. The colours show the predicted class. Next come superpoints: small patches from a geometric over-segmentation that ships with every scan in 3RScan. We average the features and the class probabilities over each superpoint. Floor and walls become structure. Then we merge. Neighbouring superpoints of the same class are joined, the most similar pair first, as long as their average features are similar enough, measured by cosine similarity. The result is a set of object pieces. Compare it with the annotation. The pieces are smaller than the real objects: a couch may be cut into several parts. Keep that in mind, because it turns out to matter. The grouping has two knobs: the similarity threshold and the neighbourhood radius. We chose them separately for each encoder, on training rooms only, by one fixed rule: the highest relocalization success first, then the best instance quality.

## How we test

**[20:45] A fair test**

Now, how do we test all this fairly? We use the whole validation split of 3RScan: 47 rooms. Each room has a reference scan, the map, and one or more rescans, the visits. That gives 110 map and visit pairs, with 383 objects that really moved, 236 of them by at least 10 cm. Every pair gets one random rigid transform, stored once and for all: a uniformly random rotation, and a shift of up to two metres along each axis. It is applied to the visit before any method sees it. So every method faces exactly the same problem. No validation pair was used to choose any setting. All thresholds were picked on separate training rooms. This matters: if you tune on your test data, your numbers come out too optimistic. We compare against four baselines. FPFH with RANSAC, and FPFH with TEASER++, both refined with ICP, which are training-free. And the learned aligners SGAligner and SG-PGM, run with the weights their authors released.

**[21:53] Reading the numbers like a scientist**

With only 110 pairs, every success rate has some uncertainty. If a method solves 98 of the 110 pairs, the true rate could plausibly be anywhere from about 82 to 94 percent. That range is a 95 percent Wilson interval, and you should read every percentage in this lecture with such a range in mind. To compare two methods, we use the exact McNemar test. The idea is simple. Look at the same 110 pairs. Pairs that both methods solve, or both fail, tell us nothing about which method is better. Only the pairs where exactly one of them succeeds count. If the two methods were equally good, each of those disagreements would be a coin flip. The p-value says how surprising the observed split would be under that coin-flip assumption. A split of six to zero gives p = 0.031: rare enough to call the difference significant. A split of five to five tells us nothing at all. So here is our rule. We only call a method better when p is below 0.05. Otherwise we say that the difference is not significant, even if one number looks bigger.

**[23:05] Measuring time fairly**

Finally, time. We report two numbers. The time per pair processes both scans from scratch: segmentation, graphs and relocalization. Time online assumes the map was processed once, earlier, so only the new scan has to be handled now. That is the lifelong setting. Every method was timed on the same machine, one at a time. The neural encoders run on a GPU, while the FPFH baselines run on a CPU. Keep that caveat in mind when we compare speeds.

## Results: relocalization

**[23:37] RQ1: How accurate is relocalization from objects?**

Time for results. Our first research question: how accurate is relocalization from object matches? We start with the annotated segmentation. CLANKER relocalizes 98 of the 110 visits at 20 cm and 20°: 89.1 percent. The dense baselines: FPFH with RANSAC solves 104 visits, 94.5 percent, and FPFH with TEASER++ solves 100, 90.9 percent. And the learned scene-graph aligners solve only about a third of the visits: SGAligner 31.8 percent, and SG-PGM 33.6 percent. Is RANSAC really better than CLANKER here? The paired test says yes. RANSAC solves 6 pairs that CLANKER misses, and CLANKER solves none that RANSAC misses, so p = 0.031. Against TEASER++, the difference is not significant. So what do we conclude? Using only a few dozen object matches, CLANKER plays in the same league as dense registration over tens of thousands of points. It is slightly behind RANSAC on these pairs, and far ahead of the learned aligners.

**[24:53] When a method fails, how does it fail?**

But success is not the whole story. What happens when a method fails? Look at wrong poses: a pose that is returned with confidence, but is more than 20 cm or 20° off. CLANKER returns only 5 wrong poses, as few as any method. RANSAC returns 6, TEASER++ and SGAligner 10 each, and SG-PGM 73. And of CLANKER's 12 failures, 7 are declines, cases where it said I don't know. Remember why this matters: a robot can recover from no answer. It cannot easily recover from a confident, wrong answer.

**[25:31] What a random rotation does**

Next, a revealing experiment. We ran the methods a second time with the visits already aligned to the map, which is the setting the learned aligners were trained in. Look at the learned aligners. SGAligner drops from 79.1 percent with aligned visits to 31.8 percent under a random transform. SG-PGM drops from 74.5 to 33.6 percent. They lose more than half of their success, just because the scan is turned. CLANKER solves 89.1 percent in both cases. Its descriptors and its distance test do not depend on the frame at all, so the transform cannot hurt it. What can we infer? This is consistent with how the learned aligners work: their networks read object points in the coordinates they are given, so they learned the frame along with the objects. A method for revisits should be invariant to the frame by construction. One small detail. At the strict threshold of 10 cm and 10°, CLANKER goes from 78.2 to 72.7 percent. Its rotation errors stay below one degree, but a tiny rotation error is magnified into centimetres when the scene sits far from the frame's origin, and the random shift moves it further away.

**[26:51] Why the distance test works**

Why does the distance test work so well? Here we look at every pair of candidates in all 110 visits. In blue, pairs where both matches are correct and static. In orange, pairs that involve a wrong or a moved match. The horizontal axis is the distance mismatch, divided by the tolerance. The test accepts everything left of the dashed line. It keeps 90.9 percent of the good pairs, and lets through 23.3 percent of the bad ones. 23 percent sounds like a lot. But remember the clique. A wrong match does not just have to pass this test once; it has to pass it against every member of the static set at the same time. That is why the static set comes out clean.

**[27:35] Success across thresholds**

This plot shows success as we vary the threshold, from strict on the left to loose on the right. Solid lines are CLANKER's variants, dashed lines the dense baselines, and dotted lines the learned aligners. The strong methods all rise steeply. When they succeed, they succeed precisely: their median rotation error is about one degree, and their median translation error about 4 cm. And on the right, with pre-aligned visits, the learned aligners recover, which is the same story we just saw.

## Results: no annotation

**[28:07] RQ2: Does CLANKER need annotated objects?**

Our second research question: does CLANKER need the annotated segmentation? Now we replace the human annotation with predicted pieces. With Utonia, CLANKER relocalizes 103 of the 110 visits, 93.6 percent. With Sonata 98, and with Concerto 97. Surprisingly, Utonia's pieces do a little better than the human annotation. But is that real? The paired test says: Utonia solves 5 pairs that the annotation misses, and loses none, so p = 0.063. That is just above our threshold. So we cannot claim that it is better. We can only say that it is not worse. None of the three encoders is significantly different from the annotation. Against RANSAC, Utonia is level, with p equal to one, while Sonata, Concerto and the annotation are significantly behind. The conclusion: CLANKER does not need human annotation. A frozen, off-the-shelf encoder plus a simple grouping is enough, and with the best encoder it matches dense registration. One caveat: we ran fifteen paired tests and did not correct for multiple comparisons, so treat borderline p-values with care.

**[29:24] A puzzle - poor segments, good relocalization**

Here is a puzzle. Look at the predicted segments themselves. Measured against the human objects, they are poor. Instance AP@50, a standard score out of 100, is only between 2.2 and 6.8, and every annotated object is cut into 2.6 to 3.7 pieces. Look at this room. It has 19 annotated objects, but Utonia's grouping produces 79 pieces, Sonata 99, and Concerto 106. And segmentation scores do not even rank the encoders the right way. Utonia is best on every segmentation measure, and best at relocalization too. But Sonata, the weakest segmenter, relocalizes just as well as Concerto. So how can such poor segments relocalize as well as perfect ones?

**[30:15] Relocalization prefers small, consistent pieces**

We can see the answer in the tuning data. Each dot is one grouping setting, tried on the training rooms. Horizontally, the number of pieces per annotated object. Vertically, the relocalization success. Success rises with the number of pieces. The rank correlation is between 0.72 and 0.83 for the three encoders. And the settings that come closest to one piece per object, the ones that look best by segmentation scores, relocalize at most 85.9 percent, against 88.5 percent for the chosen settings. A likely reason: relocalization does not need whole objects. It needs pieces that are cut the same way in both visits. A couch cut into three consistent parts gives three good matches instead of one. Finer graphs give more candidates and larger static sets: with Utonia, 15.5 static members on average, against 13.3 with the annotation. But a word of caution, like a good scientist. These dots are related settings of one single method, not a controlled experiment. So this is evidence, not proof, that over-segmentation helps, and we have not tested the reason in isolation.

**[31:31] Two more lessons from the ablations**

Two more observations. First, ICP matters more with predicted pieces. With only the centroid pose and no ICP, the annotation reaches 84.5 percent, but predicted pieces only 71.8 to 82.7 percent. A piece's centre depends on how the object happened to be cut, so it is less precise. Second, labels versus instances. We tried the annotated instances with Utonia's class labels. That combination drops to 80.9 percent: 9 pairs lost and none gained, p = 0.004. Wrong labels on whole objects remove good matches. But letting candidates match across classes, with a cost penalty, does not change a single outcome for Utonia. So with small pieces, the class restriction is not what limits success.

## Results: cost

**[32:24] RQ3: What does it cost?**

Our third research question: what does it cost? With the annotation given, CLANKER takes only 0.24 seconds per pair, nearly 20 times less than RANSAC. But that comparison is unfair, because it counts no segmentation at all. With predicted segmentation, a pair takes about 2.1 seconds, and most of that time, 74 to 82 percent, is the segmentation itself. Matching and the clique together take only milliseconds. That is still 2.2 to 2.3 times faster than FPFH with RANSAC, and about 7 to 12 percent slower than TEASER++. In the lifelong setting, where the map was processed earlier, a new visit takes about one second: 4.5 times less than RANSAC, and 1.7 times less than TEASER++. Now the caveats, stated honestly. The encoders run on a GPU, while the FPFH baselines run on a CPU, and the superpoints were precomputed. Both favour CLANKER. So the fair summary is: comparable speed, with a much smaller problem to solve.

## Results: moved objects

**[33:34] RQ4: Can it find what moved?**

Our fourth research question: can CLANKER find the objects that moved? Here we use the annotated segmentation. Let us go back to our example room. In this visit, five objects really moved. CLANKER finds four of them: the couch, the table and both chairs, each matched to the right object in the new scan, with its motion. The arrows go from the old position to the new one. It misses the door, which swung by 14 cm and was left unmatched. And it raises one false alarm: the static re-check believes that the ventilator shifted by 14 cm, although it did not.

**[34:13] Moved objects over all 110 visits**

Over all 110 pairs, CLANKER finds 52.5 percent of the objects that moved by at least 10 cm, with 40 percent precision. In other words, of every five objects it calls moved, two really moved and went where it says. That gives an F1 score of 45.4. The baseline matches objects by their nearest centre, after the same pose, without looking at their points. It reaches an F1 of only 31.9, and it raises 296 false alarms on static objects, against 105 for CLANKER. And when CLANKER is right, it is precise: 93.8 percent of its correct moves are placed within 10 cm.

**[34:57] What makes the difference?**

What makes the difference? Remove the static re-check, and recall drops from 52.5 to 36.9 percent. Many moved objects were hiding inside the static set, turned or shifted only a little. Checking the points is what helps. On moves of 10 to 20 cm, the hardest ones, CLANKER finds 56.1 percent, against 28.8 percent for the nearest centre baseline. Groups, on the other hand, do not help yet. Without them, F1 is slightly higher, 46.2. Only 17 of the 53 objects labelled as moving in a group really moved. And the estimated pose costs little. With the true pose, recall rises to 58.9 percent, but precision falls to 35.8, and F1 is 44.5. So pose errors are not what limits change detection.

**[35:52] Where the misses and false alarms come from**

Where do the missed moves go? Of the 112 moves of at least 10 cm that CLANKER missed, 33 were too small to see once the pose was applied, 31 were left unmatched, 30 were matched to the wrong instance of the same class, 11 had an identical object standing in their old place, and 7 were in visits where CLANKER declined. And the false alarms? Of the 105 static objects wrongly labelled as moved, 66 are soft or hinged: pillows, cushions, curtains, plants and doors. Their shape changes between visits, so a rigid test sees motion where there is only deformation. One last honest note. On the training rooms used to choose the thresholds, precision was 58 percent, against 40 percent here. So the thresholds partly overfit those rooms, which is exactly why we never tune on the test set. The conclusion: change detection works, finding about half of the real moves, but it is harder than relocalization. And the pose is not what limits it: with the true pose, the F1 score is 44.5 instead of 45.4. The errors come from things a better pose cannot fix: small moves, other instances of the same class getting in the way, and soft objects that change shape.

## When it fails

**[37:13] Learning from failures**

Every method fails sometimes, and failures teach us the most. Of the 110 pairs, 21 fail with at least one of the four segmentations. They fall into a few groups, and we will look at each one.

**[37:27] Near misses that every method shares**

First, near misses. On 3 pairs, all four CLANKER variants and both FPFH baselines return the same pose, to within 0.13° and 0.6 cm. Yet that pose is 3.5 to 4.6° and 22 to 34 cm away from the reference alignment. When six different methods agree that closely, the error is shared by every method, so it does not come from CLANKER's matching. We did not investigate further where it comes from.

**[37:59] Repeated layouts**

Second, repeated layouts. Here is a café with a row of identical table sets and no walls. Shift everything by one table set, and almost every distance still agrees. CLANKER does exactly that on one rescan, with three of the four segmentations, ending 5° and 2.3 to 2.4 metres off. Distances alone cannot break this kind of symmetry. You need something that is not repeated, like a wall, a door, or the appearance of the objects.

**[38:30] Symmetric rooms**

Third, symmetric rooms. In a small living room with a sofa, two armchairs, a coffee table and a TV, the layout looks almost the same when it is turned around. On its two rescans, the encoder variants decline three times, return poses rotated by 167 to 169° twice, and succeed once. Both FPFH baselines also fail on one of the rescans. Notice that in this room, declining is the right behaviour, and CLANKER declines more often than it guesses.

**[39:04] Failures that depend on the segmentation**

Finally, some failures depend on the segmentation. Sonata fails on 5 of the 9 rescans of one room, four of them with rotations off by 90 to 179°, where Utonia fails on none. And Concerto declines 4 pairs that every other variant solves. So the choice of encoder matters most in a few difficult rooms.

## Limitations

**[39:28] Limitations and future work**

Let us be honest about the limits. First, ambiguous geometry. Our tests use distances and heights, which cannot tell a room from its mirror image, and repeated layouts allow several consistent static sets. Cues that break the symmetry, and keeping several pose hypotheses, are natural next steps. Second, scope. Moved objects were evaluated only with annotated segmentation. Objects that were added, removed, or simply not seen need visibility reasoning that we did not do. And a real lifelong map needs per-object histories over many visits. Third, segmentation. Our grouping starts from the superpoints released with 3RScan, from which the annotation itself was built, so their boundaries already respect the objects. A robot would have to compute its own over-segmentation, and that cost is not counted. And fourth, evaluation. Everything comes from one indoor dataset of reconstructed meshes, the timings compare GPU encoders with CPU baselines, and some steps are randomized, so repeated runs can differ slightly.

## Recap

**[40:37] Five take-aways**

Let us wrap up with five take-aways. One. Objects that did not move keep their mutual distances. A maximum clique of distance-consistent matches finds them, without knowing the pose. Two. From a few dozen object matches, CLANKER relocalizes 89 percent of the visits with annotated objects, and 88 to 94 percent with predicted pieces, with few wrong poses, and the random transform does not change its success rate. Three. A frozen encoder and a simple grouping can replace human annotation, and the settings that relocalize best over-segment rather than recover whole objects. Four. The same consistency idea, plus checks on the points, finds about half of the objects that moved by at least 10 cm, with far fewer false alarms than matching by the nearest centre. And five. Be honest about failure. Declining is better than guessing, and repeated or symmetric rooms remain the hard cases. Thank you for watching. I hope you now understand not only what CLANKER does, but why it works, and where it does not.
