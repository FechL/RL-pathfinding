import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'controllers/micromouse'))
from mapless.q_agent import SparseQAgent
from mapless.env import MaplessEnv


def test_sparse_q_updates_and_terminal_bootstrap(tmp_path):
    env=MaplessEnv(); obs,_=env.reset(seed=17)
    q=SparseQAgent(env.action_space.low,env.action_space.high,seed=17,candidates=8)
    action,meta=q.act(obs)
    next_obs,reward,term,trunc,_=env.step(action)
    result=q.update(obs,meta['action_index'],reward,next_obs,term)
    assert np.isfinite(result['td_error']) and result['unique_states']>=1
    before=q.values(q.key(next_obs)).copy()
    q.update(next_obs,0,1.,next_obs,True)
    np.testing.assert_allclose(q.values(q.key(next_obs))[0],.15)
    assert len(q.actions)==8 and q.actions.shape==(8,2)
    path=q.save(tmp_path/'checkpoint.pkl'); loaded=SparseQAgent.load(path)
    assert loaded.steps==q.steps and loaded.action_bank_sha256==q.action_bank_sha256
    np.testing.assert_array_equal(loaded.actions,q.actions)
    assert loaded.act(obs)[1]['action_index']==q.act(obs)[1]['action_index']
    env.close()


def test_q_agent_uses_finite_numeric_continuous_candidates():
    q=SparseQAgent([0.,-2.7],[.23,2.7],seed=42,candidates=64)
    assert np.all(q.actions>=np.array([0.,-2.7])) and np.all(q.actions<=np.array([.23,2.7]))
    assert np.unique(q.actions,axis=0).shape[0]>60
    assert q.actions.dtype==np.float32


def test_environment_checkpoint_resume_exact_transition():
    a=MaplessEnv(); obs,_=a.reset(seed=51); a.step(np.array([.1,.3],np.float32))
    state=a.state_dict(); b=MaplessEnv(); b.reset(seed=99); b.load_state_dict(state)
    action=np.array([.12,-.2],np.float32)
    ax=a.step(action); bx=b.step(action)
    np.testing.assert_array_equal(ax[0],bx[0])
    assert ax[1:4]==bx[1:4]
    assert ax[4]['distance_to_goal']==bx[4]['distance_to_goal']
    a.close(); b.close()
