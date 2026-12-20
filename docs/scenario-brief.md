# Brief: describe a system and the failures a map would miss

Written for: someone, or an agent, who has **not** seen this project's code. Your descriptions become
a blind test, so please do not read the rest of the repository before you write them.

## Why we ask

We simulate failures that spread through connected systems (a cloud platform, a supply chain, a
power grid). Our simulator spreads failures only along the links drawn on a map. Real failures also
travel through causes that are **not** on the map: two data centres on the same river, two services
that use the same library, two suppliers in the same port. We want to know whether a reader who
understands what the parts *are* can name such causes better than a blind search can.

So we need realistic systems and realistic hidden causes, written by people and agents who do not
know how our method works. If you invent an arbitrary cause, the test is wasted. The value is in
causes that make sense once named, and that a list of links alone would miss.

## What to write

Produce **one system** with this shape (plain text or JSON, your choice):

1. **The system.** A name, a domain in one line, and 12 to 40 parts. For each part: an id, what it
   is, and what it depends on. Example: `mill-2, a steel mill, draws power from grid-north and ore
   from port-1`.

2. **Three to six hidden causes.** Each is a sentence that a newcomer could believe, with:
   - **The mechanism**, in words. *When the river is low, every plant that cools with river water
     overheats at once.*
   - **Which parts it ties together**, by their ids. *Affects mill-2, mill-5, smelter-1.*
   - **Why a map of dependencies would miss it.** *None of these plants feeds another; they only
     share the river.*
   - **How strong and how often**, in rough words. *Rare, once every few summers, but severe.*

3. **One line per cause on where you got it**: common knowledge, a named public incident, or
   invented but plausible. We keep invented ones apart in the results.

## Rules

- **Only public or common knowledge.** No real company's private details, no real person, nothing
  from behind a login. Fictional but realistic is best.
- **Causes must have a meaning**, not a random pairing. The test is whether meaning helps; a cause
  that is just "these two random parts fail together" defeats the purpose.
- **Do not describe how to attack anything.** We model how failures spread, not how to cause them.
  "A heatwave raises the failure rate of cooling" is in scope. "Send this packet to crash the
  router" is not, and we will drop it.
- **Keep each system self-contained.** We should be able to read it without any other document.

## What happens next

We turn each system into a simulation, hide the causes from the planner, and measure three things on
held-out incidents: how much the hidden cause costs, how much a blind search recovers, and how much
a reader who is *told what the parts are* recovers on top. You will not be named. If you are an
agent, say which model and version you are, so we can report the mix.
