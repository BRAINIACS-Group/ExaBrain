#ifndef EXABRAIN_ADAVN_H
#define EXABRAIN_ADAVN_H

#include <deal.II/base/function.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/types.h>

#include <string>
#include <vector>

namespace ADAVN
{
  constexpr dealii::types::boundary_id lumen = 1;
  constexpr dealii::types::boundary_id outer = 2;
  constexpr dealii::types::boundary_id ends = 3;

  struct Parameters
  {
    static void declare_parameters(dealii::ParameterHandler &prm);
    void parse_parameters(dealii::ParameterHandler &prm);
    void check_prepared_selection(const std::string &forcing_path) const;

    bool enabled;
    bool setup_only;
    std::string forcing_file;
    std::string mesh_file;
    std::string stop_file;
    std::string case_name;
    unsigned int vessel_id;
    double start_m;
    double end_m;
    double wall_thickness_mm;
    unsigned int radial_cells;
    unsigned int circumferential_cells;
    unsigned int axial_cells;
  };

  // ExaBrain coordinates and displacements are in mm. CSV coordinates and
  // areas are in SI, with time and arclength relative to the selected beat
  // and section.
  class WallMotion : public dealii::Function<3>
  {
  public:
    explicit WallMotion(const std::string &path);
    double period() const;
    double length_mm() const;
    double displacement_mm(double z, double time) const;

    // The branch solves for a displacement increment on each time step.
    void set_step(double previous_time, double current_time);
    void vector_value(const dealii::Point<3> &point,
                      dealii::Vector<double> &values) const override;

  private:
    double station_displacement_mm(unsigned int z, double phase) const;
    std::vector<double> positions;
    std::vector<double> times;
    std::vector<std::vector<double>> area;
    std::vector<double> mean_radius_mm;
    double previous_time = 0.0;
  };
}

#endif
