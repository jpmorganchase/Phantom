from dataclasses import dataclass

import pytest

import phantom as ph

from . import MockEnv, IncrementingSampler, MockStrategicAgent


def test_agent_supertypes_in_env_1():
    # USING STANDARD AGENT_SUPERTYPES PARAMETER STYLE
    agents = [MockStrategicAgent("a1"), MockStrategicAgent("a2")]

    network = ph.Network(agents)

    s1 = IncrementingSampler(0)
    s2 = IncrementingSampler(10)

    agent_supertypes = {
        "a1": MockStrategicAgent.Supertype(type_value=s1),
        "a2": MockStrategicAgent.Supertype(type_value=s2),
    }

    # sampler sampled 1st time
    env = ph.PhantomEnv(1, network, agent_supertypes=agent_supertypes)

    assert set(env._samplers) == set([s1, s2])

    assert env.agents["a1"].supertype == agent_supertypes["a1"]
    assert env.agents["a1"].type == MockStrategicAgent.Supertype(1)

    assert env.agents["a2"].supertype == agent_supertypes["a2"]
    assert env.agents["a2"].type == MockStrategicAgent.Supertype(11)

    assert env.agents["a1"].supertype.type_value == s1
    assert env.agents["a2"].supertype.type_value == s2

    # sampler sampled 2nd time
    env.reset()

    assert env.agents["a1"].type == MockStrategicAgent.Supertype(2)
    assert env.agents["a2"].type == MockStrategicAgent.Supertype(12)


def test_agent_supertypes_in_env_2():
    # USING DICTIONARY AGENT_SUPERTYPES PARAMETER STYLE
    agents = [MockStrategicAgent("a1"), MockStrategicAgent("a2")]

    network = ph.Network(agents)

    s1 = IncrementingSampler(0)
    s2 = IncrementingSampler(10)

    agent_supertypes = {
        "a1": {"type_value": s1},
        "a2": {"type_value": s2},
    }

    # sampler sampled 1st time
    env = ph.PhantomEnv(1, network, agent_supertypes=agent_supertypes)

    assert set(env._samplers) == set([s1, s2])

    assert env.agents["a1"].type == MockStrategicAgent.Supertype(1)
    assert env.agents["a1"].supertype == MockStrategicAgent.Supertype(type_value=s1)

    assert env.agents["a2"].type == MockStrategicAgent.Supertype(11)
    assert env.agents["a2"].supertype == MockStrategicAgent.Supertype(type_value=s2)

    assert env.agents["a1"].supertype.type_value == s1
    assert env.agents["a2"].supertype.type_value == s2

    # sampler sampled 2nd time
    env.reset()

    assert env.agents["a1"].type == MockStrategicAgent.Supertype(2)
    assert env.agents["a2"].type == MockStrategicAgent.Supertype(12)


def test_agent_supertypes_in_env_bad():
    agents = [MockStrategicAgent("a1"), MockStrategicAgent("a2")]

    network = ph.Network(agents)

    agent_supertypes = {"a1": {"wrong": 1.0}, "a2": {}}

    with pytest.raises(Exception):
        ph.PhantomEnv(1, network, agent_supertypes=agent_supertypes)


def test_env_supertype_in_env_1():
    # USING STANDARD ENV_SUPERTYPES PARAMETER STYLE
    s1 = IncrementingSampler(0)

    env_supertype = MockEnv.Supertype(type_value=s1)

    # sampler sampled 1st time
    env = MockEnv(env_supertype=env_supertype)

    assert set(env._samplers) == set([s1])

    assert env.env_type is None
    assert env.env_supertype == MockEnv.Supertype(s1)

    # sampler sampled 2nd time
    env.reset()

    assert env.env_type == MockEnv.Supertype(2)


def test_env_supertype_in_env_2():
    # USING DICTIONARY ENV_SUPERTYPES PARAMETER STYLE
    s1 = IncrementingSampler(0)

    env_supertype = MockEnv.Supertype(type_value=s1)

    # sampler sampled 1st time
    env = MockEnv(env_supertype={"type_value": s1})

    assert set(env._samplers) == set([s1])

    assert env.env_type is None
    assert env.env_supertype == env_supertype

    # sampler sampled 2nd time
    env.reset()

    assert env.env_type == MockEnv.Supertype(2)


def test_env_supertype_in_env_bad():
    with pytest.raises(Exception):
        MockEnv(env_supertype={"xxx": 0.0})


def test_env_type_passed_to_agent():
    class MockAgent(ph.Agent):
        def __init__(self, *args, num_steps=None, **kwargs):
            super().__init__(*args, **kwargs)

            self.num_steps = num_steps

            self.param = 0.0

        def generate_messages(self, ctx):
            self.param = ctx.env_view.supertype_param

    class MockEnv(ph.PhantomEnv):
        @dataclass
        class Supertype(ph.Supertype):
            param: float = 0.0

        @dataclass(frozen=True)
        class View(ph.EnvView):
            supertype_param: float

        def view(self, agent_views):
            return self.View(
                self.current_step,
                self.current_step / self.num_steps,
                self.env_type.param,
            )

        def __init__(self, **kwargs):
            network = ph.StochasticNetwork([MockAgent("a1")])

            super().__init__(num_steps=10, network=network, **kwargs)

    env = MockEnv(env_supertype=MockEnv.Supertype(IncrementingSampler(0.0)))

    # sampler value = 1.0 (env.__init__())

    env.reset()

    # sampler value = 2.0 (env.reset())

    env.step({})

    assert env["a1"].param == 2.0

    env.reset()

    # sampler value = 3.0 (env.reset())

    env.step({})

    assert env["a1"].param == 3.0


@pytest.mark.parametrize("as_dict", [False, True])
def test_shared_sampler_can_be_sampled_independently(as_dict):
    sampler = IncrementingSampler(0)
    template = MockStrategicAgent.Supertype(type_value=sampler)
    values = {"type_value": sampler} if as_dict else template
    env = ph.PhantomEnv(
        2,
        ph.Network([MockStrategicAgent("a1"), MockStrategicAgent("a2")]),
        agent_supertypes={"a1": values, "a2": values},
        manage_supertypes=False,
    )
    assert env._samplers == []
    assert env["a1"].supertype.type_value is sampler
    assert env["a2"].supertype.type_value is sampler
    assert [env[aid].type.type_value for aid in ("a1", "a2")] == [1, 2]
    env.reset()
    assert [env[aid].type.type_value for aid in ("a1", "a2")] == [3, 4]
    env.reset()
    assert [env[aid].type.type_value for aid in ("a1", "a2")] == [5, 6]
    assert template._managed is False


def test_default_sampling_still_shares_values():
    sampler = IncrementingSampler(0)
    template = MockStrategicAgent.Supertype(type_value=sampler)
    env = ph.PhantomEnv(
        2,
        ph.Network([MockStrategicAgent("a1"), MockStrategicAgent("a2")]),
        agent_supertypes={"a1": template, "a2": template},
    )
    assert [env[aid].type.type_value for aid in ("a1", "a2")] == [1, 1]
    env.reset()
    assert [env[aid].type.type_value for aid in ("a1", "a2")] == [2, 2]


@pytest.mark.parametrize("independent_first", [False, True])
def test_independent_environment_does_not_change_managed_template(independent_first):
    sampler = IncrementingSampler(0)
    template = MockStrategicAgent.Supertype(type_value=sampler)

    def make_env(managed):
        return ph.PhantomEnv(
            2,
            ph.Network([MockStrategicAgent("a1"), MockStrategicAgent("a2")]),
            agent_supertypes={"a1": template, "a2": template},
            manage_supertypes=managed,
        )

    first = make_env(not independent_first)
    second = make_env(independent_first)
    managed, independent = (second, first) if independent_first else (first, second)
    managed.reset()
    assert managed["a1"].type.type_value == managed["a2"].type.type_value
    independent.reset()
    assert independent["a1"].type.type_value != independent["a2"].type.type_value
    assert template._managed is True


def test_environment_and_agents_can_sample_shared_sampler_independently():
    class SamplingEnv(ph.PhantomEnv):
        @dataclass
        class Supertype(ph.Supertype):
            type_value: float

    sampler = IncrementingSampler(0)
    env = SamplingEnv(
        2,
        ph.Network([MockStrategicAgent("a1"), MockStrategicAgent("a2")]),
        env_supertype={"type_value": sampler},
        agent_supertypes={aid: {"type_value": sampler} for aid in ("a1", "a2")},
        manage_supertypes=False,
    )
    assert [env[aid].type.type_value for aid in ("a1", "a2")] == [1, 2]
    env.reset()
    assert env.env_type.type_value == 3
    assert [env[aid].type.type_value for aid in ("a1", "a2")] == [4, 5]


@pytest.mark.parametrize("kind", ["fsm", "stackelberg"])
def test_derived_environments_forward_sampling_policy(kind):
    network = ph.Network([MockStrategicAgent("a1"), MockStrategicAgent("a2")])
    sampler = IncrementingSampler(0)
    template = MockStrategicAgent.Supertype(type_value=sampler)
    kwargs = {
        "num_steps": 2,
        "network": network,
        "manage_supertypes": False,
        "agent_supertypes": {"a1": template, "a2": template},
    }
    if kind == "fsm":
        env = ph.FiniteStateMachineEnv(
            initial_stage="one",
            stages=[ph.FSMStage("one", ["a1", "a2"], next_stages=["one"])],
            **kwargs,
        )
    else:
        env = ph.StackelbergEnv(leader_agents=["a1"], follower_agents=["a2"], **kwargs)
    assert [env[aid].type.type_value for aid in ("a1", "a2")] == [1, 2]
    env.reset()
    assert [env[aid].type.type_value for aid in ("a1", "a2")] == [3, 4]


@pytest.mark.parametrize("independent_first", [False, True])
def test_environment_template_isolated_between_sampling_modes(independent_first):
    class SamplingEnv(ph.PhantomEnv):
        @dataclass
        class Supertype(ph.Supertype):
            type_value: float

    template = SamplingEnv.Supertype(IncrementingSampler(0))

    def make_env(managed):
        return SamplingEnv(2, env_supertype=template, manage_supertypes=managed)

    first = make_env(not independent_first)
    second = make_env(independent_first)
    managed, independent = (second, first) if independent_first else (first, second)
    assert template._managed is True
    assert managed.env_supertype is template
    assert independent.env_supertype is not template
    managed.reset()
    before = managed.env_type.type_value
    independent.reset()
    assert independent.env_type.type_value == before + 1
    managed.reset()
    assert managed.env_type.type_value == before + 2
