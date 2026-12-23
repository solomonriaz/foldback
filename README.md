# foldback

[![tests](https://github.com/solomonriaz/foldback/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/foldback/actions/workflows/tests.yml)

Rebuilds a shape in space from what is known about the distances between its points: exact, noisy, or only that two points are close. From nothing but the list of which residues touch, it rebuilds a protein to 2.0 Å, about half the distance from one residue to the next, in 0.1 seconds. That is the middle of 25 real proteins. If some entries of the list are wrong, it names most of them.

![A protein as it was measured and as it was rebuilt from its list of contacts, and the error when only some of the contacts are known](proteins.svg)

```python
import numpy as np
from foldback import Bounds, distance, fold

# 100 points in a cube. For 750 pairs of them we know how far apart they are.
rng = np.random.default_rng(1)
points = rng.uniform(-10, 10, (100, 3))
i, j = np.triu_indices(100, 1)
some = rng.permutation(len(i))[:750]
pairs = list(zip(i[some], j[some]))
far = np.linalg.norm(points[i[some]] - points[j[some]], axis=1)
far[7] += 9  # one of them is wrong

bounds = Bounds(100)
bounds.set(pairs, far, far)
shape = fold(bounds)
a, b, off = shape.misses[0]
print(f"{distance(shape.points, points, mirror=True):.3f} from the true shape")
print(f"points {a} and {b} do not fit, by {abs(off):.1f}")

# A protein of 60 residues: a strand, a turn and a second strand beside the first.
hairpin = Bounds.chain(60)
hairpin.touch([(k, 59 - k) for k in range(27)])
shape = fold(hairpin)
ends = np.linalg.norm(shape.points[0] - shape.points[59])
length = np.linalg.norm(shape.points[0] - shape.points[29])
print(f"{ends:.1f} Å from end to end, {length:.1f} Å long, {len(shape.misses)} contacts missed")
```

```
0.083 from the true shape
points 67 and 96 do not fit, by 8.1
8.0 Å from end to end, 30.8 Å long, 3 contacts missed
```

## Inspired by Google DeepMind

The first [AlphaFold](https://deepmind.google/discover/blog/alphafold-using-ai-for-scientific-discovery-2020/) worked in two steps. A neural network predicted how far apart the residues of a protein are, and then the shape was built from these distances, going downhill over the whole chain at once ([Senior and others](https://doi.org/10.1038/s41586-019-1923-7), 2020). The second step fascinated me. How much does a shape follow from its distances alone? There is no neural network here and nothing is predicted. The distances have to be given. This is an independent project. It is not affiliated with Google DeepMind.

## How it works

**Bounds.** Each pair of points has a shortest and a longest distance. For a protein some of them are always true: the next residue is 3.8 Å away, the one after it 5.0 to 7.3 Å, and no two are closer than 4 Å. A contact means at most 8 Å.

**A first guess.** Two points are at most as far apart as the shortest way between them over known pairs. The points are placed so that they fit these distances as well as possible. This is classical distance geometry ([Havel, Kuntz and Crippen](https://doi.org/10.1007/BF02460044), 1983).

**Five dimensions.** In three dimensions a chain that starts on the wrong side of another cannot pass through it. In five it can go around. So the shape is improved in five dimensions first, and then the two extra ones are pressed flat. The idea is from [Crippen](https://doi.org/10.1002/jcc.540030404) (1982). Each step is one of L-BFGS, which learns from its last ten steps how the slope changes ([Liu and Nocedal](https://doi.org/10.1007/BF01589116), 1989).

**Left or right?** A shape and its mirror image have the same distances. But in proteins nearly all helices turn to the right, and strands side by side are twisted in one direction. foldback counts both and turns the shape over if most of it is the wrong way round. Other shapes may come out as their mirror image.

**Wrong distances.** A pair that is far off pulls less and less, so it cannot bend the whole shape. foldback then starts again without the pairs that did not fit, up to five times, and keeps the shape that fits the most pairs. In a protein a contact rarely comes alone, so one of the starts leaves out all contacts that have no other near them.

## Results

From `results.json`, written by `python benchmark.py`. The 25 proteins have 84 to 167 residues and are in the package [MDAnalysisTests](https://pypi.org/project/MDAnalysisTests/). There were 50. I wrote and tuned foldback with one half and ran this benchmark on the other half once. The error is the root of the mean square distance between the rebuilt and the measured residues, after one is laid over the other. Two different proteins of this set are 15 Å apart, so an error of that size means that nothing was found.

**Only some of the contacts are known.** Errors in Å, middle of 25 proteins:

| Contacts known | foldback | Random starts | Shortest ways | foldback below 4 Å | Right way round |
| --- | --- | --- | --- | --- | --- |
| 100% | 2.0 | 4.6 | 6.5 | 24 of 25 | 25 of 25 |
| 50% | 4.8 | 10.2 | 9.8 | 5 of 25 | 25 of 25 |
| 30% | 5.9 | 11.8 | 12.5 | 0 of 25 | 24 of 25 |
| 20% | 7.2 | 12.5 | 16.1 | 0 of 25 | 23 of 25 |
| 10% | 11.3 | 13.6 | 23.8 | 0 of 25 | 16 of 25 |

- With all contacts, foldback is also told that all other pairs do not touch. With fewer, it knows nothing about the others.
- "Random starts" goes downhill in three dimensions with the same function from three random shapes and keeps the best one. "Shortest ways" is the first guess alone. For both I took whichever mirror image is closer to the truth. foldback had to choose by itself.
- Published work on this question also finds that all contacts give the fold ([Vendruscolo, Kussell and Domany](https://doi.org/10.1016/S1359-0278%2897%2900041-2), 1997) and that a good choice of few is enough ([Sathyapriya and others](https://doi.org/10.1371/journal.pcbi.1000584), 2009). Here the few are drawn at random.

**Some contacts are wrong.** All real contacts are given, and with them pairs that are in truth more than 12 Å apart:

| Wrong entries | Error in Å | Below 4 Å | Wrong ones named | Right ones named |
| --- | --- | --- | --- | --- |
| 5% | 3.2 | 19 of 25 | 403 of 509 | 1 of 9,663 |
| 10% | 3.8 | 13 of 25 | 881 of 1,074 | 12 of 9,663 |
| 20% | 5.0 | 8 of 25 | 2,057 of 2,417 | 99 of 9,663 |

**Measured distances.** Random pairs, each distance wrong by about 1 Å:

| Distances per residue | Error in Å | Worst | Below 4 Å |
| --- | --- | --- | --- |
| 2 | 9.1 | 16.5 | 1 of 25 |
| 4 | 2.8 | 4.6 | 23 of 25 |
| 8 | 1.2 | 1.6 | 25 of 25 |

## Where it fails

- **Ends that touch nothing.** Nothing says where a loose end is. The worst protein with all contacts, 1BVY, is 4.8 Å off because its last ten residues have almost no contacts and are 18 Å away from their place.
- **A long helix on its own** comes out bent. The list of contacts is the same for a straight and a slightly bent one.
- **Few contacts and mostly helices.** The two mirror images then fit almost equally well. With 30% of the contacts, 2XCJ came out as its mirror image, 11.8 Å from the truth, where the other one would have been 6.2 Å away.
- **Wrong contacts that agree with each other.** A pair is left out because it does not fit the others. If many wrong ones describe the same wrong shape, foldback cannot know.

## Run it

```
git clone https://github.com/solomonriaz/foldback
cd foldback
pip install -e ".[dev]"
pytest
python benchmark.py
```

The benchmark needs one more package: `pip install -e ".[bench]"`. It takes about three minutes.

## Limitations

Only the backbone is rebuilt, one point for each residue. The time grows faster than the square of the number of points, so it is made for hundreds of points, not for thousands. This is a study of what distances can tell. To solve a structure from measurements, use a program made for that, such as [Xplor-NIH](https://nmr.cit.nih.gov/xplor-nih/).

## License

MIT, for the code in this repository.
