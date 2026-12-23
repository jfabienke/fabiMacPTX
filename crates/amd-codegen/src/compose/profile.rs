// SPDX-License-Identifier: MIT OR Apache-2.0
//! Immutable measurements. Store complete objects, including every stage of a graph.
//! A profile is evidence about compiler output, never a source of executable bytes.
use crate::AmdArtifact;
use std::collections::BTreeMap;

mod store;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Workload {
    pub device_stack: String,
    pub objective: String,
    pub domain: String,
    /// Ordered sequences. Index zero is always the incumbent.
    pub objects: Vec<Vec<Vec<u8>>>,
}

impl Workload {
    pub fn new(
        stack: &str,
        objective: &str,
        domain: String,
        programs: &[Vec<&AmdArtifact>],
    ) -> Self {
        Self {
            device_stack: stack.into(),
            objective: objective.into(),
            domain,
            objects: programs
                .iter()
                .map(|chain| chain.iter().map(|a| a.hsaco_bytes().to_vec()).collect())
                .collect(),
        }
    }
}

/// One verified training or holdout sweep. Each pair is the forward and
/// reverse median in ns for the entire logical operation, including all stages.
#[derive(Clone, Debug)]
pub struct Sweep {
    pub run_id: String,
    pub input_id: String,
    pub workload: Workload,
    pub medians: Vec<[u64; 2]>,
    pub outputs_ok: bool,
    pub guards_ok: bool,
    pub inputs_ok: bool,
}

impl Sweep {
    fn valid(&self) -> bool {
        let w = &self.workload;
        self.outputs_ok
            && self.guards_ok
            && self.inputs_ok
            && !self.run_id.is_empty()
            && !self.input_id.is_empty()
            && !w.device_stack.is_empty()
            && !w.domain.is_empty()
            && matches!(w.objective.as_str(), "resident" | "dispatch" | "end_to_end")
            && (2..=3).contains(&w.objects.len())
            && self.medians.len() == w.objects.len()
            && self.medians.iter().flatten().all(|n| *n > 0)
            && w.objects.iter().enumerate().all(|(i, seq)| {
                !seq.is_empty()
                    && seq.iter().all(|bytes| !bytes.is_empty())
                    && !w.objects[..i].contains(seq)
            })
    }
}

#[derive(Clone, Debug, Default)]
pub struct Profiles(BTreeMap<Workload, Record>);

#[derive(Clone, Copy, Debug)]
struct Record {
    choice: usize,
    saving_ns: u64,
    retired: bool,
}

impl Record {
    const RETIRED: Self = Self {
        choice: 0,
        saving_ns: 0,
        retired: true,
    };
}

/// Incremental setup cost over the incumbent, amortized across identical launches.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub extra_setup_ns: u64,
    pub expected_launches: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Decision {
    pub choice: usize,
    pub reason: &'static str,
    pub saving_ns: u64,
    pub break_even_launches: Option<u64>,
}

impl Decision {
    pub(super) fn incumbent(reason: &'static str) -> Self {
        Self {
            choice: 0,
            reason,
            saving_ns: 0,
            break_even_launches: None,
        }
    }
}

impl Profiles {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Freeze a single challenger on training. A losing confirmation cannot
    /// authorize a second choice. Duplicate keys invalidate previous evidence.
    pub fn record(&mut self, train: Sweep, confirm: Sweep) -> Result<usize, &'static str> {
        if let Some(record) = self.0.get_mut(&train.workload) {
            *record = Record::RETIRED;
            return Err("duplicate_profile");
        }
        if !train.valid()
            || !confirm.valid()
            || train.workload != confirm.workload
            || train.run_id == confirm.run_id
            || train.input_id == confirm.input_id
        {
            return Err("invalid_evidence");
        }
        let score = |i: usize| train.medians[i][0].max(train.medians[i][1]);
        let best = (1..train.medians.len())
            .min_by_key(|&i| score(i))
            .ok_or("no_candidate")?;
        let tie = (1..train.medians.len()).any(|j| j != best && score(j) == score(best));
        let win = !tie
            && [&train, &confirm].iter().all(|run| {
                (0..2).all(|d| {
                    u128::from(run.medians[0][d]) * 100 >= u128::from(run.medians[best][d]) * 103
                })
            });
        let choice = if win { best } else { 0 };
        // Charge against the least favorable paired saving, including holdout.
        let mut saving_ns = u64::MAX;
        for sweep in [&train, &confirm] {
            for d in 0..2 {
                saving_ns = saving_ns.min(sweep.medians[0][d] - sweep.medians[choice][d]);
            }
        }
        self.0.insert(
            train.workload,
            Record {
                choice,
                saving_ns,
                retired: false,
            },
        );
        Ok(choice)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn winners(&self) -> usize {
        self.0.values().filter(|r| r.choice != 0).count()
    }

    /// Reconfirm an existing choice without promoting another schedule.
    /// A failed check or lost margin retires this exact key until a new import.
    pub fn recheck(&mut self, train: Sweep, confirm: Sweep) -> Result<(), &'static str> {
        if train.workload != confirm.workload {
            return Err("inconsistent_recheck");
        }
        let record = self.0.get_mut(&train.workload).ok_or("unknown_profile")?;
        let mut fresh = Self::default();
        let choice = fresh.record(train, confirm);
        if record.choice != 0 && choice == Ok(record.choice) {
            *record = fresh.0.into_values().next().ok_or("empty_recheck")?;
        } else {
            *record = Record::RETIRED;
        }
        Ok(())
    }

    pub fn decide(&self, w: &Workload, budget: Option<Budget>) -> Decision {
        let Some(record) = self.0.get(w) else {
            return Decision::incumbent("no_match");
        };
        if record.retired {
            return Decision::incumbent("retired");
        }
        if record.choice == 0 {
            return Decision::incumbent("unconfirmed");
        }
        let minimum = budget.map(|b| b.extra_setup_ns.div_ceil(record.saving_ns).max(1));
        let pays = budget
            .zip(minimum)
            .is_none_or(|(b, n)| b.expected_launches >= n);
        Decision {
            choice: if pays { record.choice } else { 0 },
            reason: if pays { "confirmed" } else { "setup_cost" },
            saving_ns: record.saving_ns,
            break_even_launches: minimum,
        }
    }

    pub fn lookup(&self, w: &Workload) -> usize {
        self.decide(w, None).choice
    }
}
