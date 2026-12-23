// SPDX-License-Identifier: MIT OR Apache-2.0
//! Read paired benchmark reports, never import executable code.
use amd_codegen::compose::{Profiles, Sweep, Workload};
use kir_eval::json::{Val, parse};

fn sweep(row: &Val) -> Result<Sweep, String> {
    let obj = row.as_obj()?;
    let field = |key: &str| {
        obj.get(key)
            .ok_or_else(|| format!("missing evidence field {key}"))
    };
    let string = |key: &str| field(key)?.as_str().map(String::from);
    let mut objects = Vec::new();
    for object in field("objects_hex")?.as_arr()? {
        let s = object.as_str()?;
        if !s.is_ascii() || s.len() % 2 != 0 {
            return Err("invalid object encoding".into());
        }
        let bytes = (0..s.len())
            .step_by(2)
            .map(|p| u8::from_str_radix(&s[p..p + 2], 16).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        objects.push(vec![bytes]);
    }
    let mut medians = Vec::new();
    for pair in field("medians_ns")?.as_arr()? {
        let [a, b] = pair.as_arr()? else {
            return Err("expected paired medians".into());
        };
        medians.push([a.as_u64()?, b.as_u64()?]);
    }
    // Schema 1 records the forward sequence followed by the reverse.
    // Recompute nearest-rank p95 and median from each 11-sample run.
    let samples = field("samples_ns")?.as_arr()?;
    let p95 = field("p95_ns")?.as_arr()?;
    let warmup = field("warmup_ns")?.as_arr()?;
    if samples.len() != 2 * medians.len()
        || p95.len() != samples.len()
        || warmup.len() != samples.len()
    {
        return Err("incomplete timing rows".into());
    }
    for (i, row) in samples.iter().enumerate() {
        let mut times = row
            .as_arr()?
            .iter()
            .map(Val::as_u64)
            .collect::<Result<Vec<_>, _>>()?;
        times.sort_unstable();
        let j = i.min(samples.len() - 1 - i);
        let direction = usize::from(i >= medians.len());
        if times.len() != 11
            || times[0] == 0
            || warmup[i].as_u64()? == 0
            || times[5] != medians[j][direction]
            || times[10] != p95[i].as_u64()?
        {
            return Err("invalid or inconsistent timing samples".into());
        }
    }
    Ok(Sweep {
        run_id: string("run_id")?,
        input_id: string("input_id")?,
        workload: Workload {
            device_stack: string("device_stack")?,
            objective: string("objective")?,
            domain: string("domain")?,
            objects,
        },
        medians,
        outputs_ok: field("outputs_ok")? == &Val::Bool(true),
        inputs_ok: field("inputs_ok")? == &Val::Bool(true),
        guards_ok: field("guards_ok")? == &Val::Bool(true),
    })
}
fn pairs(path: &str) -> Result<Vec<(Sweep, Sweep)>, String> {
    let value = parse(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)?;
    let obj = value.as_obj()?;
    if obj
        .get("schema")
        .ok_or("missing evidence version")?
        .as_u64()?
        != 1
    {
        return Err("unsupported evidence version".into());
    }
    let mut rows = Vec::new();
    for pair in obj.get("pairs").ok_or("missing evidence pairs")?.as_arr()? {
        let [a, b] = pair.as_arr()? else {
            return Err("expected training and confirmation".into());
        };
        rows.push((sweep(a)?, sweep(b)?));
    }
    Ok(rows)
}

pub(super) fn load(path: &str) -> Result<Profiles, String> {
    let mut profiles = Profiles::default();
    for (a, b) in pairs(path)? {
        profiles.record(a, b)?;
    }
    Ok(profiles)
}

pub(super) fn command(args: &[String]) -> Result<(), String> {
    let [action, file, flag, path] = args else {
        return Err("amd profile import|recheck <evidence.json> --out <profiles>".into());
    };
    if flag != "--out" || file == path {
        return Err("provide a separate --out profile path".into());
    }
    let profiles = match action.as_str() {
        "import" => {
            if std::path::Path::new(path)
                .try_exists()
                .map_err(|e| e.to_string())?
            {
                return Err("profile already exists, recheck or use a new path".into());
            }
            load(file)?
        }
        "recheck" => {
            let mut profiles = Profiles::load(path)?;
            let mut checked = std::collections::BTreeSet::new();
            for (train, confirm) in pairs(file)? {
                if !checked.insert(train.workload.clone()) {
                    return Err("duplicate_profile".into());
                }
                profiles.recheck(train, confirm)?;
            }
            if checked.is_empty() {
                return Err("empty evidence".into());
            }
            profiles
        }
        _ => return Err("expected profile import or recheck".into()),
    };
    if profiles.is_empty() {
        return Err("empty evidence".into());
    }
    profiles.save(path).map_err(|e| e.to_string())?;
    println!(
        r#"{{"ok":true,"profiles":{},"winners":{}}}"#,
        profiles.len(),
        profiles.winners()
    );
    Ok(())
}

pub(super) fn selection(
    profiles: &Profiles,
    workload: &Workload,
    expected: Option<u64>,
    cost: Option<u64>,
    setup: std::time::Duration,
) -> (usize, String) {
    let budget = expected.map(|expected_launches| amd_codegen::compose::Budget {
        extra_setup_ns: cost.unwrap_or_else(|| setup.as_nanos().min(u128::from(u64::MAX)) as u64),
        expected_launches,
    });
    let d = profiles.decide(workload, budget);
    let mut info = format!(
        r#","profile_reason":"{}","saving_ns":{}"#,
        d.reason, d.saving_ns
    );
    if let Some(b) = budget {
        let minimum = d
            .break_even_launches
            .map_or_else(|| "null".to_owned(), |n| n.to_string());
        info.push_str(&format!(
            r#","extra_setup_ns":{},"expected_launches":{},"break_even_launches":{minimum}"#,
            b.extra_setup_ns, b.expected_launches
        ));
    }
    (d.choice, info)
}

#[cfg(test)]
mod tests {
    use super::{parse, sweep};

    #[test]
    fn raw_samples_must_match_each_direction() -> Result<(), String> {
        let rows = (1..=4).map(|n| vec![n; 11]).collect::<Vec<_>>();
        let source = format!(
            r#"{{"run_id":"test","input_id":"one","objects_hex":["01","02"],
            "device_stack":"mock","objective":"resident","domain":"test",
            "outputs_ok":true,"inputs_ok":true,"guards_ok":true,"warmup_ns":[9,8,7,6],
            "samples_ns":{rows:?},"p95_ns":[1,2,3,4],"medians_ns":[[1,4],[2,3]]}}"#
        );
        assert!(sweep(&parse(&source)?).is_ok());
        for corrupt in [
            source.replace("[2,3]", "[3,2]"),
            source.replace("[1,2,3,4]", "[1,2,3,5]"),
            source.replace("[9,8,7,6]", "[1,1]"),
            source.replace(&format!("{rows:?}"), "[]"),
        ] {
            assert!(sweep(&parse(&corrupt)?).is_err());
        }
        Ok(())
    }
}
